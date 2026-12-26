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

#ifdef __APPLE__
#include <stdio.h>
#include <stdlib.h>

extern const char *nvkmd_nvgpu_classify_va(struct nvkmd_dev *dev, uint64_t va);

static int s_diag_as = -1;
static inline bool diag_as_on(void) {
   if (s_diag_as < 0) {
      const char *v = getenv("NVK_DIAG_COMPUTE");
      s_diag_as = (v && v[0] == '1') ? 1 : 0;
   }
   return s_diag_as != 0;
}
static uint64_t g_as_total;
static uint64_t g_tlas_cnt, g_tlas_max_leaves, g_tlas_ttu_ok, g_tlas_refit;
static uint64_t g_blas_cnt, g_blas_max_leaves, g_blas_ttu_ok, g_blas_non_opaque, g_blas_refit, g_blas_too_small, g_as_copy_cnt;
static simple_mtx_t g_diag_as_mtx = SIMPLE_MTX_INITIALIZER;

void
nvk_as_diag_flush(struct nvk_device *dev, bool force)
{
   if (!dev)
      return;
   if (dev->diag_ttu_mem)
      nvk_ttu_diag_flush(dev, false);
   if (!dev->diag_as_mem || !dev->diag_as_mem->map)
      return;
   simple_mtx_lock(&g_diag_as_mtx);
   while (dev->diag_as_printed < dev->diag_as_slots) {
      uint32_t i = dev->diag_as_printed;
      const struct nvk_bvh_header *h =
         (const struct nvk_bvh_header *)((const uint8_t *)dev->diag_as_mem->map + i * 64u);
      if (h->compacted_size == 0u && !force)
         break;
      uint32_t active_int = 0u;
      if (h->leaf_nodes_offset >= NVK_BVH_ROOT_NODE_OFFSET)
         active_int = (h->leaf_nodes_offset - NVK_BVH_ROOT_NODE_OFFSET) /
                      sizeof(struct nvk_bvh_box_node);
      const char *kind = dev->diag_as_meta[i].is_tlas ? "TLAS" : "BLAS";
      const char *rf = dev->diag_as_meta[i].is_refit ? ":refit" : "";
      fprintf(stderr,
              "[as-hdr #%u] %s%s leaves=%u active_int=%u ttu_off=%u ttu_root=%u "
              "ttu_inv=0x%x va=0x%llx\n",
              i, kind, rf,
              dev->diag_as_meta[i].leaves, active_int,
              h->ttu_offset, h->ttu_root, h->ttu_invalid,
              (unsigned long long)dev->diag_as_meta[i].va);
      fflush(stderr);
      dev->diag_as_printed++;
   }
   simple_mtx_unlock(&g_diag_as_mtx);
}
#endif

static const uint32_t nvk_bvh_ttu_spv[] = {
#include "bvh/ttu.spv.h"
};

static const uint32_t nvk_bvh_ttu_refit_spv[] = {
#include "bvh/ttu_refit.spv.h"
};

static const uint32_t nvk_bvh_encode_spv[] = {
#include "bvh/encode.spv.h"
};

#include "bvh/nvk_omm.h"
static const uint32_t nvk_bvh_omm_spv[] = {
#include "bvh/omm.spv.h"
};
static const uint32_t nvk_bvh_copy_spv[] = {
#include "bvh/copy.spv.h"
};
#include "nv_push_cl90c0.h"

static struct nvk_compute_state
nvk_bvh_begin(struct nvk_cmd_buffer *cmd)
{
   struct nvk_compute_state save = cmd->state.cs;
   nvk_cmd_invalidate_compute_state(cmd);
   struct nv_push *p = nvk_cmd_buffer_push(cmd, 1);
   P_IMMD_WORD(p, NV90C0, SET_RENDER_ENABLE_OVERRIDE, MODE_ALWAYS_RENDER);
   return save;
}

static void
nvk_bvh_end(struct nvk_cmd_buffer *cmd, const struct nvk_compute_state *save)
{
   struct nv_push *p = nvk_cmd_buffer_push(cmd, 1);
   P_IMMD_WORD(p, NV90C0, SET_RENDER_ENABLE_OVERRIDE, MODE_USE_RENDER_ENABLE);
   nvk_descriptor_state_fini(cmd, &cmd->state.cs.descriptors);
   cmd->state.cs = *save;
}

static_assert(sizeof(struct nvk_bvh_header) == NVK_BVH_ROOT_NODE_OFFSET, "root offset");
static_assert(offsetof(struct nvk_bvh_header, ttu_offset) == 40, "copy.comp ttu_offset");
static_assert(offsetof(struct nvk_bvh_header, ttu_root) == 44, "TTU publication");
static_assert(offsetof(struct nvk_bvh_header, ttu_invalid) == 48, "copy.comp ttu_invalid");
static_assert(NVK_TTU_WRAPPER_SIZE == 0x780u, "copy.comp wrapper size");
static_assert(NVK_TTU_FLAG_FORCE_OPAQUE_ONLY == (1u << 31), "copy.comp flag");
static_assert(sizeof(struct nvk_ttu_args) == 40, "TTU push layout");
static_assert(sizeof(struct nvk_ttu_refit_args) == 32, "TTU refit push layout");
static_assert(sizeof(struct nvk_omm_args) == 96, "omm.comp push layout");
static_assert(sizeof(struct nvk_bvh_triangle_node) == 48, "OMM triangle layout");
static_assert(offsetof(struct nvk_bvh_triangle_node, primitive_id) == 40, "OMM primitive ID");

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

#include "nvk_ttu_build.h"

static bool
nvk_bvh_use_ploc(void)
{
   static int s_ploc = -1;
   if (s_ploc < 0) {
      const char *v = getenv("NVK_BVH_LBVH");
      s_ploc = (v && v[0] == '1') ? 0 : 1;
   }
   return s_ploc != 0;
}

static bool
nvk_bvh_tlas_ploc(void)
{
   static int s_tlas_ploc = -1;
   if (s_tlas_ploc < 0) {
      const char *v = getenv("NVK_BVH_TLAS_PLOC");
      s_tlas_ploc = (v && v[0] == '1') ? 1 : 0;
   }
   return s_tlas_ploc != 0;
}

static void
nvk_as_get_build_config(VkDevice device,
                        struct vk_acceleration_structure_build_state *state)
{
   const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
   VK_FROM_HANDLE(nvk_device, dev, device);
   const bool allow = nvk_device_physical(dev)->gb205_ttu &&
                      (info->flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
   const VkGeometryTypeKHR type = vk_get_as_geometry_type(info);
   const bool refit = allow && info->mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR &&
                      state->leaf_node_count > 0 && info->srcAccelerationStructure != VK_NULL_HANDLE &&
                      (type == VK_GEOMETRY_TYPE_TRIANGLES_KHR ||
                       type == VK_GEOMETRY_TYPE_INSTANCES_KHR ||
                       type == VK_GEOMETRY_TYPE_AABBS_KHR);
   /* Use Mesa's PLOC SAH builder for static BLASes (matches Mesa runtime default:
    * skips ALLOW_UPDATE / PREFER_FAST_BUILD so refits keep LBVH topology & fast build). */
   const bool static_blas_ploc =
      !refit && nvk_bvh_use_ploc() && state->leaf_node_count > 4 &&
      type == VK_GEOMETRY_TYPE_TRIANGLES_KHR &&
      !(info->flags & (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR |
                       VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR));
   const bool tlas_ploc =
      !refit && nvk_bvh_use_ploc() && nvk_bvh_tlas_ploc() && state->leaf_node_count > 4 &&
      type == VK_GEOMETRY_TYPE_INSTANCES_KHR && !allow;
   const bool use_ploc = static_blas_ploc || tlas_ploc;
   state->config.internal_type = refit ? VK_INTERNAL_BUILD_TYPE_REFIT :
                                 (use_ploc ? VK_INTERNAL_BUILD_TYPE_PLOC :
                                  VK_INTERNAL_BUILD_TYPE_LBVH);
   /* Vulkan preserves inactive primitive membership, but instance masks may change. */
   state->config.updateable = allow && type == VK_GEOMETRY_TYPE_INSTANCES_KHR;
   /* 60-bit Morton keys (20 bits/axis) prevent coarse-grid collisions on large TLAS scenes. */
   state->config.u64_keys = !refit && nvk_bvh_use_ploc() &&
                            (type == VK_GEOMETRY_TYPE_INSTANCES_KHR);
   state->config.late_pair_compression = false;
   state->config.build_flags = 0;
}

static VkDeviceSize
nvk_as_get_size(UNUSED VkDevice device,
                const struct vk_acceleration_structure_build_state *state)
{
   VK_FROM_HANDLE(nvk_device, dev, device);
   const VkGeometryTypeKHR type = vk_get_as_geometry_type(state->build_info);
   return nvk_ttu_layout(nvk_device_physical(dev)->gb205_ttu, type,
                         state->leaf_node_count).size;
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

static const uint32_t nvk_bvh_refit_spv[] = {
#include "bvh/refit.spv.h"
};

struct nvk_refit_args {
   uint64_t src, ir, header;
   uint32_t leaf_count, ir_stride, src_stride, pass;
};
static_assert(sizeof(struct nvk_refit_args) == 40, "refit.comp push layout");

/* Direct in-place GB205 12-wide BLAS refit (2 passes, 1 barrier — skips
 * binary refit/encode/classify/rebuild). */
static bool
nvk_as_ttu_refit(VkCommandBuffer commandBuffer, struct vk_device *device,
                 struct vk_meta_device *meta,
                 const struct vk_acceleration_structure_build_args *args,
                 const struct vk_acceleration_structure_build_state *states,
                 uint32_t build_count,
                 bool *any_normal_out)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   const struct nvk_physical_device *pdev = nvk_device_physical(nvk_cmd_buffer_device(cmd));
   uint32_t first = build_count;
   bool any_normal = false;
   for (uint32_t i = 0; i < build_count; i++) {
      if (nvk_as_can_fast_ttu_refit(pdev, &states[i])) {
         if (first == build_count)
            first = i;
      } else {
         any_normal = true;
      }
   }
   *any_normal_out = any_normal;
   if (first == build_count)
      return true;

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult res = vk_get_bvh_build_pipeline_layout(device, meta,
                                                   sizeof(struct nvk_ttu_refit_args), &layout);
   if (res == VK_SUCCESS)
      res = vk_get_bvh_build_pipeline_spv(device, meta, VK_META_OBJECT_KEY_DRIVER_OFFSET + 5,
                                          nvk_bvh_ttu_refit_spv, sizeof(nvk_bvh_ttu_refit_spv),
                                          sizeof(struct nvk_ttu_refit_args), args, 0, &pipeline, false);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return false;
   }

   const struct vk_device_dispatch_table *disp = &device->dispatch_table;
   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   /* The common leaf stage already emitted a compute barrier. */
   for (uint32_t pass = 0; pass < 2; pass++) {
      if (pass)
         vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
      for (uint32_t i = first; i < build_count; i++) {
         const struct vk_acceleration_structure_build_state *state = &states[i];
         if (!nvk_as_can_fast_ttu_refit(pdev, state))
            continue;
         const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
         VK_FROM_HANDLE(vk_acceleration_structure, dst, info->dstAccelerationStructure);
         const uint32_t ir_stride = vk_ir_node_size(VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                                                    state->config.build_flags);
         const uint64_t ir_va = info->scratchData.deviceAddress + state->scratch.ir_offset;
         const uint64_t scratch_va = ir_va + (uint64_t)state->leaf_node_count * ir_stride;
         const struct nvk_ttu_refit_args pc = {
            .bvh = vk_acceleration_structure_get_va(dst),
            .ir = ir_va,
            .scratch = scratch_va,
            .leaf_count = state->leaf_node_count,
            .pass = pass,
         };
         disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                0, sizeof(pc), &pc);
         const uint32_t nodes_cap = NVK_TTU_NODE_CAPACITY(state->leaf_node_count);
         const uint32_t groups = DIV_ROUND_UP(nodes_cap, 64u);
         disp->CmdDispatch(commandBuffer, MIN2(groups, 65535u), DIV_ROUND_UP(groups, 65535u), 1);
      }
   }
   return true;
}

/* Restore the source topology in IR before any destination writes, so
 * in-place and out-of-place updates use the same encoder and TTU pass. */
static bool
nvk_as_refit(VkCommandBuffer commandBuffer, struct vk_device *device,
             struct vk_meta_device *meta,
             const struct vk_acceleration_structure_build_args *args,
             const struct vk_acceleration_structure_build_state *states,
             uint32_t build_count)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   const struct nvk_physical_device *pdev = nvk_device_physical(nvk_cmd_buffer_device(cmd));
   uint32_t first = 0;
   while (first < build_count &&
          (states[first].config.internal_type != VK_INTERNAL_BUILD_TYPE_REFIT ||
           nvk_as_can_fast_ttu_refit(pdev, &states[first])))
      ++first;
   if (first == build_count)
      return true;

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult res = vk_get_bvh_build_pipeline_layout(device, meta,
                                                    sizeof(struct nvk_refit_args), &layout);
   if (res == VK_SUCCESS)
      res = vk_get_bvh_build_pipeline_spv(device, meta, VK_META_OBJECT_KEY_DRIVER_OFFSET + 4,
                                          nvk_bvh_refit_spv, sizeof(nvk_bvh_refit_spv),
                                          sizeof(struct nvk_refit_args), args, 0, &pipeline, false);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return false;
   }

   const struct vk_device_dispatch_table *disp = &device->dispatch_table;
   disp->CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   /* The common leaf stage already emitted a compute barrier. */
   for (uint32_t pass = 0; pass < 2; pass++) {
      if (pass)
         vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
      for (uint32_t i = first; i < build_count; i++) {
         const struct vk_acceleration_structure_build_state *state = &states[i];
         if (state->config.internal_type != VK_INTERNAL_BUILD_TYPE_REFIT ||
             nvk_as_can_fast_ttu_refit(pdev, state))
            continue;
         const VkAccelerationStructureBuildGeometryInfoKHR *info = state->build_info;
         VK_FROM_HANDLE(vk_acceleration_structure, src, info->srcAccelerationStructure);
         const VkGeometryTypeKHR type = vk_get_as_geometry_type(info);
         const struct nvk_refit_args pc = {
            .src = vk_acceleration_structure_get_va(src),
            .ir = info->scratchData.deviceAddress + state->scratch.ir_offset,
            .header = info->scratchData.deviceAddress + state->scratch.header_offset,
            .leaf_count = state->leaf_node_count,
            .ir_stride = vk_ir_node_size(type, state->config.build_flags),
            .src_stride = nvk_as_leaf_node_size(type),
            .pass = pass,
         };
         disp->CmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                0, sizeof(pc), &pc);
         const uint32_t groups = DIV_ROUND_UP(state->internal_node_count, 64u);
         disp->CmdDispatch(commandBuffer, MIN2(groups, 65535u), DIV_ROUND_UP(groups, 65535u), 1);
      }
   }
   return true;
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
   bool any_normal = true;
   if (!nvk_as_ttu_refit(commandBuffer, device, meta, args, states, build_count, &any_normal))
      return;
   if (!any_normal)
      return;

   if (!nvk_as_refit(commandBuffer, device, meta, args, states, build_count))
      return;

   vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkResult res = vk_get_bvh_build_pipeline_layout(device, meta,
                                                   sizeof(struct nvk_bvh_encode_args),
                                                   &layout);
   if (res != VK_SUCCESS) {
      VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   VkPipeline pipeline = VK_NULL_HANDLE;
   res = vk_get_bvh_build_pipeline_spv(device, meta,
                                       VK_META_OBJECT_KEY_DRIVER_OFFSET,
                                       nvk_bvh_encode_spv, sizeof(nvk_bvh_encode_spv),
                                       sizeof(struct nvk_bvh_encode_args),
                                       args, 0, &pipeline, false);
   if (res != VK_SUCCESS) {
      VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   device->dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

   for (uint32_t i = 0; i < build_count; i++) {
      const struct vk_acceleration_structure_build_state *state = &states[i];
      VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
      const struct nvk_physical_device *pdev = nvk_device_physical(nvk_cmd_buffer_device(cmd));
      if (nvk_as_can_fast_ttu_refit(pdev, state))
         continue;
      VK_FROM_HANDLE(vk_acceleration_structure, dst, state->build_info->dstAccelerationStructure);
      VkGeometryTypeKHR geom_type = vk_get_as_geometry_type(state->build_info);
      uint32_t internal_count = MAX2(state->leaf_node_count, 2) - 1;
      uint32_t work_items = MAX2(MAX2(internal_count, state->leaf_node_count), 1u);

      struct nvk_ttu_layout ttu = nvk_ttu_destination(pdev->gb205_ttu, state, dst);
#ifdef __APPLE__
      if (diag_as_on()) {
         const bool is_tlas = (geom_type == VK_GEOMETRY_TYPE_INSTANCES_KHR);
         const bool is_refit = (state->config.internal_type == VK_INTERNAL_BUILD_TYPE_REFIT);
         const bool elig = nvk_ttu_eligible(state->build_info);
         const uint64_t out_va = vk_acceleration_structure_get_va(dst);
         if (is_tlas) {
            uint64_t tc = __atomic_fetch_add(&g_tlas_cnt, 1u, __ATOMIC_RELAXED);
            uint64_t prev_max = __atomic_load_n(&g_tlas_max_leaves, __ATOMIC_RELAXED);
            while (state->leaf_node_count > prev_max &&
                   !__atomic_compare_exchange_n(&g_tlas_max_leaves, &prev_max,
                                                state->leaf_node_count, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
            if (ttu.offset) __atomic_fetch_add(&g_tlas_ttu_ok, 1u, __ATOMIC_RELAXED);
            if (is_refit) __atomic_fetch_add(&g_tlas_refit, 1u, __ATOMIC_RELAXED);
            if (tc < 5u) {
               struct nvk_device *ndev = nvk_cmd_buffer_device(cmd);
               fprintf(stderr,
                       "[as-diag:TLAS #%llu] leaves=%u dst_sz=%llu ttu_sz=%u off=%u "
                       "lvl=%u nodes=%u elig=%d refit=%d va=0x%llx(%s)\n",
                       (unsigned long long)tc, state->leaf_node_count,
                       (unsigned long long)dst->size, ttu.size, ttu.offset,
                       ttu.levels, ttu.nodes, (int)elig, (int)is_refit,
                       (unsigned long long)out_va,
                       nvkmd_nvgpu_classify_va(ndev->nvkmd, out_va));
               fflush(stderr);
            }
         } else {
            __atomic_fetch_add(&g_blas_cnt, 1u, __ATOMIC_RELAXED);
            uint64_t prev_max = __atomic_load_n(&g_blas_max_leaves, __ATOMIC_RELAXED);
            while (state->leaf_node_count > prev_max &&
                   !__atomic_compare_exchange_n(&g_blas_max_leaves, &prev_max,
                                                state->leaf_node_count, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
            if (ttu.offset) {
               __atomic_fetch_add(&g_blas_ttu_ok, 1u, __ATOMIC_RELAXED);
            } else {
               struct nvk_ttu_layout raw = nvk_ttu_layout(pdev->gb205_ttu, geom_type, state->leaf_node_count);
               if (!elig) __atomic_fetch_add(&g_blas_non_opaque, 1u, __ATOMIC_RELAXED);
               else if (raw.offset && raw.size > dst->size) __atomic_fetch_add(&g_blas_too_small, 1u, __ATOMIC_RELAXED);
            }
            if (is_refit) __atomic_fetch_add(&g_blas_refit, 1u, __ATOMIC_RELAXED);
         }
         uint64_t tot = __atomic_add_fetch(&g_as_total, 1u, __ATOMIC_RELAXED);
         if ((tot % 500u) == 0u) {
            fprintf(stderr,
                    "[as-diag:sum tot=%llu] TLAS(cnt=%llu max=%llu ttu=%llu refit=%llu) "
                    "BLAS(cnt=%llu max=%llu ttu=%llu non_op=%llu small=%llu refit=%llu) copy=%llu\n",
                    (unsigned long long)tot,
                    (unsigned long long)__atomic_load_n(&g_tlas_cnt, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_tlas_max_leaves, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_tlas_ttu_ok, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_tlas_refit, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_blas_cnt, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_blas_max_leaves, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_blas_ttu_ok, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_blas_non_opaque, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_blas_too_small, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_blas_refit, __ATOMIC_RELAXED),
                    (unsigned long long)__atomic_load_n(&g_as_copy_cnt, __ATOMIC_RELAXED));
            fflush(stderr);
         }
      }
#endif
      struct nvk_bvh_encode_args encode_args = {
         .intermediate_bvh = state->build_info->scratchData.deviceAddress + state->scratch.ir_offset,
         .output_bvh = vk_acceleration_structure_get_va(dst),
         .header = state->build_info->scratchData.deviceAddress + state->scratch.header_offset,
         .output_bvh_size = ttu.size,
         .ttu_offset = ttu.offset,
         .leaf_node_count = state->leaf_node_count,
         .geometry_type = geom_type,
      };

      device->dispatch_table.CmdPushConstants(commandBuffer, layout,
                                              VK_SHADER_STAGE_COMPUTE_BIT,
                                              0, sizeof(encode_args), &encode_args);
      const uint32_t groups = DIV_ROUND_UP(work_items, 64u);
      device->dispatch_table.CmdDispatch(commandBuffer, MIN2(groups, 65535u),
                                          DIV_ROUND_UP(groups, 65535u), 1);
   }

   nvk_ttu_build(commandBuffer, device, meta, args, states, build_count);

#ifdef __APPLE__
   if (diag_as_on() && build_count > 0) {
      VK_FROM_HANDLE(nvk_cmd_buffer, dcmd, commandBuffer);
      struct nvk_device *ddev = nvk_cmd_buffer_device(dcmd);
      if (ddev->diag_as_mem) {
         nvk_as_diag_flush(ddev, false);
         bool barrier_done = false;
         for (uint32_t i = 0; i < build_count; i++) {
            const struct vk_acceleration_structure_build_state *st = &states[i];
            VK_FROM_HANDLE(vk_acceleration_structure, dst, st->build_info->dstAccelerationStructure);
            const bool is_tlas = (vk_get_as_geometry_type(st->build_info) == VK_GEOMETRY_TYPE_INSTANCES_KHR);
            const bool is_refit = (st->config.internal_type == VK_INTERNAL_BUILD_TYPE_REFIT);
            uint32_t slot = UINT32_MAX;
            simple_mtx_lock(&g_diag_as_mtx);
            uint64_t seen = ddev->diag_as_seen++;
            bool want = false;
            if (ddev->diag_as_slots < 64u) {
               if (is_tlas && ddev->diag_as_tlas_logged < 24u) {
                  want = true;
                  ddev->diag_as_tlas_logged++;
               } else if (is_refit && ddev->diag_as_refit_logged < 8u) {
                  want = true;
                  ddev->diag_as_refit_logged++;
               } else if (!is_tlas && (seen % 500u) == 0u) {
                  want = true;
               }
               if (want) {
                  slot = ddev->diag_as_slots++;
                  ddev->diag_as_meta[slot].va = vk_acceleration_structure_get_va(dst);
                  ddev->diag_as_meta[slot].leaves = st->leaf_node_count;
                  ddev->diag_as_meta[slot].is_tlas = is_tlas ? 1 : 0;
                  ddev->diag_as_meta[slot].is_refit = is_refit ? 1 : 0;
               }
            }
            simple_mtx_unlock(&g_diag_as_mtx);
            if (slot != UINT32_MAX) {
               if (!barrier_done) {
                  vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);
                  barrier_done = true;
               }
               VkDeviceMemoryCopyKHR region = {
                  .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
                  .srcRange = {
                     .address = vk_acceleration_structure_get_va(dst),
                     .size = sizeof(struct nvk_bvh_header),
                  },
                  .dstRange = {
                     .address = ddev->diag_as_mem->va->addr + slot * 64u,
                     .size = sizeof(struct nvk_bvh_header),
                  },
               };
               VkCopyDeviceMemoryInfoKHR copy_info = {
                  .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
                  .regionCount = 1,
                  .pRegions = &region,
               };
               nvk_cmd_copy_memory_ce(dcmd, &copy_info);
            }
         }
      }
   }
#endif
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
   /* REFIT uses the full IR scratch layout for both BLAS and TLAS.
    * has_update selects the separate, BLAS-only driver scratch path. */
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

void
nvk_omm_dispatch(VkCommandBuffer commandBuffer, const struct nvk_omm_args *args)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult res = vk_get_bvh_build_pipeline_layout(&dev->vk, &dev->meta,
                                                    sizeof(*args), &layout);
   if (res == VK_SUCCESS)
      res = vk_get_bvh_build_pipeline_spv(&dev->vk, &dev->meta,
                                          VK_META_OBJECT_KEY_DRIVER_OFFSET + 1,
                                          nvk_bvh_omm_spv, sizeof(nvk_bvh_omm_spv),
                                          sizeof(*args), &nvk_as_build_args, 0,
                                          &pipeline, false);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   if (args->mode == NVK_OMM_BUILD)
      vk_bvh_build_barrier_transfer_to_compute(commandBuffer);
   else if (args->mode == NVK_OMM_APPLY)
      vk_bvh_build_barrier_compute_to_compute(commandBuffer, false);

   struct nvk_compute_state save = nvk_bvh_begin(cmd);
   dev->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
   dev->vk.dispatch_table.CmdPushConstants(commandBuffer, layout,
                                            VK_SHADER_STAGE_COMPUTE_BIT,
                                            0, sizeof(*args), args);
   uint32_t groups = DIV_ROUND_UP(MIN2(args->count, 1u << 20), 64u);
   dev->vk.dispatch_table.CmdDispatch(commandBuffer, MAX2(1u, groups), 1, 1);
   nvk_bvh_end(cmd, &save);
}

/* The attachment path is deliberately limited to level zero until traversal
 * can resolve the microtriangle containing each barycentric hit. Keep the
 * public extension disabled while higher subdivision levels are unsupported. */
static void
nvk_as_apply_omm(VkCommandBuffer commandBuffer,
                 uint32_t infoCount,
                 const VkAccelerationStructureBuildGeometryInfoKHR *pInfos,
                 const VkAccelerationStructureBuildRangeInfoKHR *const *ppBuildRangeInfos)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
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
         for (uint32_t j = 0; j < omm->usageCountsCount; j++) {
            const VkMicromapUsageEXT *usage = omm->pUsageCounts ?
               &omm->pUsageCounts[j] : omm->ppUsageCounts[j];
            if (usage->count && usage->subdivisionLevel != 0) {
               vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
               return;
            }
         }
         const struct nvk_omm_args args = {
            .mode = NVK_OMM_APPLY,
            .dst = vk_acceleration_structure_get_va(dst),
            .src = mm ? mm->addr : 0,
            .table = omm->indexBuffer.deviceAddress,
            .count = total_tris,
            .geometry = g,
            .stride = omm->indexStride,
            .index_size = omm->indexType == VK_INDEX_TYPE_UINT16 ? 2 :
                          omm->indexType == VK_INDEX_TYPE_UINT32 ? 4 : 0,
            .base_triangle = omm->baseTriangle,
         };
         nvk_omm_dispatch(commandBuffer, &args);
      }
   }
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

#ifdef __APPLE__
   for (uint32_t i = 0; i < infoCount; i++) {
      const bool static_blas =
         pInfos[i].type == VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR &&
         pInfos[i].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR &&
         !(pInfos[i].flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
      for (uint32_t g = 0; g < pInfos[i].geometryCount; g++) {
         const VkAccelerationStructureGeometryKHR *geom =
            pInfos[i].ppGeometries ? pInfos[i].ppGeometries[g] : &pInfos[i].pGeometries[g];
         if (!geom)
            continue;
         if (geom->geometryType == VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
            if (static_blas) {
               nvkmd_nvgpu_record_geom_va(geom->geometry.triangles.vertexData.deviceAddress, 64U);
               nvkmd_nvgpu_record_geom_va(geom->geometry.triangles.indexData.deviceAddress, 64U);
               nvkmd_nvgpu_record_geom_va(geom->geometry.triangles.transformData.deviceAddress, 64U);
            } else {
               nvkmd_nvgpu_record_bda_va(geom->geometry.triangles.vertexData.deviceAddress, 8U);
               nvkmd_nvgpu_record_bda_va(geom->geometry.triangles.indexData.deviceAddress, 8U);
               nvkmd_nvgpu_record_bda_va(geom->geometry.triangles.transformData.deviceAddress, 8U);
            }
         } else if (geom->geometryType == VK_GEOMETRY_TYPE_INSTANCES_KHR) {
            nvkmd_nvgpu_record_bda_va(geom->geometry.instances.data.deviceAddress, 8U);
         }
      }
   }
#endif

   struct nvk_compute_state save = nvk_bvh_begin(cmd);

   vk_cmd_build_acceleration_structures(commandBuffer, &dev->vk, &dev->meta,
                                        infoCount, pInfos, ppBuildRangeInfos,
                                        &nvk_as_build_args);
   nvk_bvh_end(cmd, &save);
   if (dev->vk.enabled_features.micromapEXT)
      nvk_as_apply_omm(commandBuffer, infoCount, pInfos, ppBuildRangeInfos);
}

enum nvk_bvh_copy_mode {
   NVK_BVH_CLONE = 0,
   NVK_BVH_SERIALIZE = 1,
   NVK_BVH_DESERIALIZE = 2,
};

struct nvk_bvh_copy_args {
   uint64_t src, dst, capacity;
   uint32_t mode, instance_stride;
   uint8_t driver_uuid[VK_UUID_SIZE];
   uint8_t compat_uuid[VK_UUID_SIZE];
};

/* Change this ID when the packed BVH or serialization format changes. */
static const uint8_t nvk_bvh_version[VK_UUID_SIZE] = "NVK-BVH-v2";
static_assert(sizeof(struct nvk_bvh_copy_args) == 64, "bvh/copy.comp push layout");
static_assert(sizeof(struct vk_accel_struct_serialization_header) == 56, "serialized header");
static_assert(offsetof(struct nvk_bvh_header, compacted_size) == 24, "packed sizes");
static_assert(offsetof(struct nvk_bvh_header, instance_count) == 32, "instance table");
static_assert(offsetof(struct nvk_bvh_instance_node, bvh_ptr) == 0, "relocation offset");

static void
nvk_copy_bvh(VkCommandBuffer commandBuffer, uint64_t src, uint64_t dst,
             uint64_t capacity, enum nvk_bvh_copy_mode mode)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   struct nvk_bvh_copy_args args = {
      .src = src,
      .dst = dst,
      .capacity = capacity,
      .mode = mode,
      .instance_stride = sizeof(struct nvk_bvh_instance_node),
   };
   memcpy(args.driver_uuid, pdev->vk.properties.driverUUID, VK_UUID_SIZE);
   memcpy(args.compat_uuid, nvk_bvh_version, VK_UUID_SIZE);

   VkPipelineLayout layout;
   VkPipeline pipeline;
   VkResult res = vk_get_bvh_build_pipeline_layout(&dev->vk, &dev->meta,
                                                    sizeof(args), &layout);
   if (res == VK_SUCCESS)
      res = vk_get_bvh_build_pipeline_spv(&dev->vk, &dev->meta,
                                          VK_META_OBJECT_KEY_DRIVER_OFFSET + 2,
                                          nvk_bvh_copy_spv, sizeof(nvk_bvh_copy_spv),
                                          sizeof(args), &nvk_as_build_args, 0,
                                          &pipeline, false);
   if (res != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, res);
      return;
   }

   struct nvk_compute_state save = nvk_bvh_begin(cmd);
   dev->vk.dispatch_table.CmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                           pipeline);
   dev->vk.dispatch_table.CmdPushConstants(commandBuffer, layout,
                                             VK_SHADER_STAGE_COMPUTE_BIT,
                                             0, sizeof(args), &args);
   /* The shader reads the actual populated size from the BVH. */
   uint32_t groups = DIV_ROUND_UP(MIN2(capacity, 512u * 512u), 512u);
   dev->vk.dispatch_table.CmdDispatch(commandBuffer, MAX2(1u, groups), 1, 1);
   nvk_bvh_end(cmd, &save);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCopyAccelerationStructureKHR(
    VkCommandBuffer commandBuffer,
    const VkCopyAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
#ifdef __APPLE__
   if (diag_as_on())
      __atomic_fetch_add(&g_as_copy_cnt, 1u, __ATOMIC_RELAXED);
#endif
   nvk_copy_bvh(commandBuffer, vk_acceleration_structure_get_va(src),
                vk_acceleration_structure_get_va(dst),
                MIN2(src->size, dst->size), NVK_BVH_CLONE);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCopyAccelerationStructureToMemoryKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyAccelerationStructureToMemoryInfoKHR *pInfo)
{
   VK_FROM_HANDLE(vk_acceleration_structure, src, pInfo->src);
   nvk_copy_bvh(commandBuffer, vk_acceleration_structure_get_va(src),
                pInfo->dst.deviceAddress, src->size, NVK_BVH_SERIALIZE);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdCopyMemoryToAccelerationStructureKHR(
   VkCommandBuffer commandBuffer,
   const VkCopyMemoryToAccelerationStructureInfoKHR *pInfo)
{
   VK_FROM_HANDLE(vk_acceleration_structure, dst, pInfo->dst);
   nvk_copy_bvh(commandBuffer, pInfo->src.deviceAddress,
                vk_acceleration_structure_get_va(dst), dst->size,
                NVK_BVH_DESERIALIZE);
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
   else if (queryType == VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_BOTTOM_LEVEL_POINTERS_KHR)
      field_offset = offsetof(struct nvk_bvh_header, instance_count);

   for (uint32_t i = 0; i < accelerationStructureCount; i++) {
      VK_FROM_HANDLE(vk_acceleration_structure, as, pAccelerationStructures[i]);
      const uint64_t report_addr = nvk_query_report_addr(pool, firstQuery + i);
      /* The packed size fields are 32 bit. Zero-extend without racing the
       * low-word CE copy against a different engine's write. */
      nvk_cmd_fill_memory_ce(cmd, report_addr + 4, 4, 0);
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
   }
   nvk_cmd_mark_queries_available(cmd, pool, firstQuery, accelerationStructureCount);
}

VKAPI_ATTR void VKAPI_CALL
nvk_GetDeviceAccelerationStructureCompatibilityKHR(
    VkDevice _device,
    const VkAccelerationStructureVersionInfoKHR *pVersionInfo,
    VkAccelerationStructureCompatibilityKHR *pCompatibility)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   if (memcmp(pVersionInfo->pVersionData, pdev->vk.properties.driverUUID, VK_UUID_SIZE) == 0 &&
       memcmp(pVersionInfo->pVersionData + VK_UUID_SIZE, nvk_bvh_version, VK_UUID_SIZE) == 0)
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
   return VK_ERROR_FEATURE_NOT_PRESENT;
}
