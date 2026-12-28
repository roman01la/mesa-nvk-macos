/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_buffer.h"
#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_mme.h"
#include "nvk_physical_device.h"
#include "nvk_shader.h"
#include "nir_builder.h"

#ifdef __APPLE__
#include <stdio.h>
#include <stdlib.h>

static int s_diag_cs = -1;
static inline bool diag_cs_on(void) {
   if (s_diag_cs < 0) {
      const char *v = getenv("NVK_DIAG_COMPUTE");
      s_diag_cs = (v && v[0] == '1') ? 1 : 0;
   }
   return s_diag_cs != 0;
}
static uint32_t g_cs_diag_cnt;
#endif

#include "cl906f.h"
#include "cla0b5.h"
#include "cla0c0.h"
#include "cla1c0.h"
#include "clc0c0.h"
#include "clc5c0.h"
#include "clc6c0.h"
#include "clcbc0.h"
#include "clcdc0.h"
#include "nv_push_cl90c0.h"
#include "nv_push_cl9097.h"
#include "nv_push_cla0c0.h"
#include "nv_push_clb0c0.h"
#include "nv_push_clb1c0.h"
#include "nv_push_clc3c0.h"
#include "nv_push_clc597.h"
#include "nv_push_clc6c0.h"
#include "nv_push_clc7c0.h"
#include "nv_push_clc86f.h"

VkResult
nvk_push_dispatch_state_init(struct nvk_queue *queue, struct nv_push *p)
{
   struct nvk_device *dev = nvk_queue_device(queue);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   P_MTHD(p, NV90C0, SET_OBJECT);
   P_NV90C0_SET_OBJECT(p, {
      .class_id = pdev->info.cls_compute,
      .engine_id = 0,
   });

   if (pdev->info.cls_compute == MAXWELL_COMPUTE_A)
      P_IMMD(p, NVB0C0, SET_SELECT_MAXWELL_TEXTURE_HEADERS, V_TRUE);

   if (pdev->info.cls_compute < VOLTA_COMPUTE_A) {
      uint64_t shader_base_addr =
         nvk_heap_contiguous_base_address(&dev->shader_heap);

      P_MTHD(p, NVA0C0, SET_PROGRAM_REGION_A);
      P_NVA0C0_SET_PROGRAM_REGION_A(p, shader_base_addr >> 32);
      P_NVA0C0_SET_PROGRAM_REGION_B(p, shader_base_addr);
   }

   if (pdev->info.cls_compute >= VOLTA_COMPUTE_A) {
      /* From nvc0_screen.c:
       *
       *    "Reduce likelihood of collision with real buffers by placing the
       *    hole at the top of the 4G area. This will have to be dealt with
       *    for real eventually by blocking off that area from the VM."
       *
       * Really?!?  TODO: Fix this for realz.
       */
      uint64_t temp;

      /* shared memory window needs 4GB alignment on hopper+ */
      if (pdev->info.cls_compute >= HOPPER_COMPUTE_A)
         temp = 1ULL << 32;
      else
         temp = 0xfeULL << 24;

      P_MTHD(p, NVC3C0, SET_SHADER_SHARED_MEMORY_WINDOW_A);
      P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_A(p, temp >> 32);
      P_NVC3C0_SET_SHADER_SHARED_MEMORY_WINDOW_B(p, temp & 0xffffffff);

      temp = 0xffULL << 24;
      P_MTHD(p, NVC3C0, SET_SHADER_LOCAL_MEMORY_WINDOW_A);
      P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A(p, temp >> 32);
      P_NVC3C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B(p, temp & 0xffffffff);
   } else {
      P_MTHD(p, NVA0C0, SET_SHADER_LOCAL_MEMORY_WINDOW);
      P_NVA0C0_SET_SHADER_LOCAL_MEMORY_WINDOW(p, 0xffu << 24);

      P_MTHD(p, NVA0C0, SET_SHADER_SHARED_MEMORY_WINDOW);
      P_NVA0C0_SET_SHADER_SHARED_MEMORY_WINDOW(p, 0xfeu << 24);
   }

   return VK_SUCCESS;
}

static inline uint16_t
nvk_cmd_buffer_compute_cls(struct nvk_cmd_buffer *cmd)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   return pdev->info.cls_compute;
}

void
nvk_cmd_ensure_compute_begin(struct nvk_cmd_buffer *cmd)
{
   cmd->used_compute = true;
   if (!cmd->need_compute_begin)
      return;
   cmd->need_compute_begin = false;

   if (nvk_opt_lazy_cb_inv_enabled()) {
      struct nv_push *p = nvk_cmd_buffer_push(cmd, 4);
      if (nvk_cmd_buffer_compute_cls(cmd) >= MAXWELL_COMPUTE_B &&
          nvk_cmd_buffer_compute_cls(cmd) < AMPERE_COMPUTE_B) {
         P_IMMD(p, NVB1C0, INVALIDATE_SKED_CACHES, 0);
      }
      P_IMMD(p, NVA0C0, INVALIDATE_SHADER_CACHES_NO_WFI, {
         .constant = CONSTANT_TRUE,
      });
      return;
   }

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 8);
   if (nvk_cmd_buffer_compute_cls(cmd) >= MAXWELL_COMPUTE_B) {
      P_IMMD(p, NVB1C0, INVALIDATE_SKED_CACHES, 0);
   }
   P_IMMD(p, NVA0C0, INVALIDATE_SAMPLER_CACHE_NO_WFI, {
      .lines = LINES_ALL,
   });
   P_IMMD(p, NVA0C0, INVALIDATE_TEXTURE_HEADER_CACHE_NO_WFI, {
      .lines = LINES_ALL,
   });
   P_IMMD(p, NVA0C0, INVALIDATE_SHADER_CACHES_NO_WFI, {
      .constant = CONSTANT_TRUE,
   });
}

void
nvk_cmd_buffer_begin_compute(struct nvk_cmd_buffer *cmd,
                             const VkCommandBufferBeginInfo *pBeginInfo)
{
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      cmd->need_compute_begin = true;
      if (!nvk_lazy_subc_begin_enabled())
         nvk_cmd_ensure_compute_begin(cmd);
   }
}

void
nvk_cmd_invalidate_compute_state(struct nvk_cmd_buffer *cmd)
{
   memset(&cmd->state.cs, 0, sizeof(cmd->state.cs));
}

void
nvk_cmd_bind_compute_shader(struct nvk_cmd_buffer *cmd,
                            struct nvk_shader *shader)
{
   cmd->state.cs.shader = shader;
}

static uint32_t
nvk_compute_local_size(struct nvk_cmd_buffer *cmd)
{
   const struct nvk_shader *shader = cmd->state.cs.shader;

   return shader->info.cs.local_size[0] *
          shader->info.cs.local_size[1] *
          shader->info.cs.local_size[2];
}

static void
nvk_flush_compute_state(struct nvk_cmd_buffer *cmd,
                        uint32_t base_workgroup[3],
                        uint32_t global_size[3])
{
   nvk_cmd_ensure_compute_begin(cmd);

   struct nvk_descriptor_state *desc = &cmd->state.cs.descriptors;

   nvk_cmd_flush_image_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   nvk_cmd_flush_sampler_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   nvk_cmd_buffer_flush_push_descriptors(cmd, desc);

   nvk_descriptor_state_set_root_array(cmd, desc, cs.base_group,
                                       0, 3, base_workgroup);
   nvk_descriptor_state_set_root_array(cmd, desc, cs.group_count,
                                       0, 3, global_size);

   if (NAK_CAN_PRINTF)
      nvk_cmd_buffer_flush_printf_buffer(cmd, desc);
#ifdef __APPLE__
   {
      struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
      if (dev->diag_ttu_mem)
         nvk_descriptor_state_set_root(cmd, desc, diag_ttu_addr,
                                       dev->diag_ttu_mem->va->addr);
   }
#endif
}

static VkResult
nvk_cmd_upload_qmd(struct nvk_cmd_buffer *cmd,
                   const struct nvk_shader *shader,
                   const struct nvk_descriptor_state *desc,
                   const void *root,
                   size_t root_size,
                   uint32_t global_size[3],
                   uint64_t *qmd_addr_out,
                   uint64_t *root_desc_addr_out)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   const uint32_t min_cbuf_alignment = nvk_min_cbuf_alignment(&pdev->info);
   const uint32_t qmd_size_B = nak_qmd_size_B(&pdev->info);
   VkResult result;

   /* pre Pascal the constant buffer sizes need to be 0x100 aligned. As we
    * simply allocated a buffer and upload data to it, make sure its size is
    * 0x100 aligned.
    */
   assert(root_size % min_cbuf_alignment == 0);

   /* Allocate QMD (256 B aligned) before root_desc (64 B aligned) so root_desc
    * packs immediately after Qmd5_0 (384 B) without leaving a 128 B alignment hole. */
   uint64_t qmd_addr = 0;
   void *qmd_map = NULL;
   if (shader != NULL) {
      result = nvk_cmd_buffer_alloc_qmd(cmd, qmd_size_B, 0x100,
                                        &qmd_addr, &qmd_map);
      if (unlikely(result != VK_SUCCESS))
         return result;
      if (unlikely(nvk_diag_barriers_enabled()))
         nvk_diag_barriers_record_cmdup_cat(1, qmd_size_B);
   }

   void *root_desc_map;
   uint64_t root_desc_addr;
   result = nvk_cmd_buffer_upload_alloc(cmd, root_size, min_cbuf_alignment,
                                        &root_desc_addr, &root_desc_map);
   if (unlikely(result != VK_SUCCESS))
      return result;

   memcpy(root_desc_map, root, root_size);

   if (unlikely(nvk_diag_barriers_enabled())) {
      nvk_diag_barriers_record_cmdup_cat(0, (uint32_t)root_size);
      if (desc == &cmd->state.cs.descriptors)
         nvk_diag_barriers_record_dispatch(root_desc_addr_out != NULL, false, false);
   }

   if (shader != NULL) {
      struct nak_qmd_info qmd_info = {
         .addr = shader->hdr_addr,
         .code_size = shader->code_size,
         .smem_size = shader->info.cs.smem_size,
         .global_size = {
            global_size[0],
            global_size[1],
            global_size[2],
         },
         .dependence_counter = 0,
         .hw_dependence_counter = 0,
      };

      assert(shader->cbuf_map.cbuf_count <= ARRAY_SIZE(qmd_info.cbufs));
      for (uint32_t c = 0; c < shader->cbuf_map.cbuf_count; c++) {
         const struct nvk_cbuf *cbuf = &shader->cbuf_map.cbufs[c];

         struct nvk_buffer_address ba;
         if (cbuf->type == NVK_CBUF_TYPE_ROOT_DESC) {
            ba = (struct nvk_buffer_address) {
               .base_addr = root_desc_addr,
               .size = root_size,
            };
         } else {
            ASSERTED bool direct_descriptor =
               nvk_cmd_buffer_get_cbuf_addr(cmd, desc, shader, cbuf, &ba);
            assert(direct_descriptor);
         }

         if (ba.size > 0) {
            assert(ba.base_addr % min_cbuf_alignment == 0);
            ba.size = align(ba.size, min_cbuf_alignment);
            ba.size = MIN2(ba.size, NVK_MAX_CBUF_SIZE);

            qmd_info.cbufs[qmd_info.num_cbufs++] = (struct nak_qmd_cbuf) {
               .index = c,
               .addr = ba.base_addr,
               .size = ba.size,
            };
         }
      }

      uint32_t qmd[NAK_MAX_QMD_DWORDS];
      assert(qmd_size_B <= sizeof(qmd));
      nak_fill_qmd(&pdev->info, &shader->info, &qmd_info, qmd, qmd_size_B);
      memcpy(qmd_map, qmd, qmd_size_B);
   }

   *qmd_addr_out = qmd_addr;
   if (root_desc_addr_out != NULL)
      *root_desc_addr_out = root_desc_addr;

   return VK_SUCCESS;
}

static bool
nvk_opt_compact_cs_root_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_OPT_COMPACT_CS_ROOT");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

VkResult
nvk_cmd_flush_cs_qmd(struct nvk_cmd_buffer *cmd,
                     const struct nvk_cmd_state *state,
                     uint32_t global_size[3],
                     uint64_t *qmd_addr_out,
                     uint64_t *root_desc_addr_out)
{
   const struct nvk_descriptor_state *desc = &state->cs.descriptors;
   STATIC_ASSERT((sizeof(desc->root) & 0xff) == 0);
   const size_t compact_sz =
      offsetof(struct nvk_root_descriptor_table, dynamic_buffers);
   STATIC_ASSERT((offsetof(struct nvk_root_descriptor_table, dynamic_buffers) & 0xff) == 0);
   const size_t root_size =
      (nvk_opt_compact_cs_root_enabled() && !desc->has_dynamic_buffers)
         ? compact_sz
         : sizeof(desc->root);

   return nvk_cmd_upload_qmd(cmd, state->cs.shader, desc,
                             desc->root, root_size,
                             global_size,
                             qmd_addr_out, root_desc_addr_out);
}

void
nvk_mme_add_cs_invocations(struct mme_builder *b)
{
   struct mme_value group_count_x = mme_load(b);
   struct mme_value group_count_y = mme_load(b);
   struct mme_value group_count_z = mme_load(b);

   /* Y and Z are 16b, so this cant't overflow */
   struct mme_value cs1 =
      mme_mul_32x32_32_free_srcs(b, group_count_y, group_count_z);
   struct mme_value64 cs2 =
      mme_umul_32x32_64_free_srcs(b, group_count_x, cs1);
   struct mme_value local_size = mme_load(b);
   struct mme_value64 count =
      mme_umul_32x64_64_free_srcs(b, local_size, cs2);

   struct mme_value accum_hi = nvk_mme_load_scratch(b, CS_INVOCATIONS_HI);
   struct mme_value accum_lo = nvk_mme_load_scratch(b, CS_INVOCATIONS_LO);
   struct mme_value64 accum = mme_value64(accum_lo, accum_hi);

   mme_add64_to(b, accum, accum, count);

   STATIC_ASSERT(NVK_MME_SCRATCH_CS_INVOCATIONS_HI + 1 ==
                 NVK_MME_SCRATCH_CS_INVOCATIONS_LO);

   mme_mthd(b, NVK_SET_MME_SCRATCH(CS_INVOCATIONS_HI));
   mme_emit(b, accum.hi);
   mme_emit(b, accum.lo);

   mme_free_reg64(b, accum);
}

void
nvk_dispatch_unaligned(VkCommandBuffer commandBuffer,
                       uint32_t invocations_x,
                       uint32_t invocations_y,
                       uint32_t invocations_z)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   const struct nvk_shader *shader = cmd->state.cs.shader;
   assert(shader != NULL);

   uint32_t unaligned_size[3] = { invocations_x, invocations_y, invocations_z };
   nvk_descriptor_state_set_root_array(cmd, &cmd->state.cs.descriptors,
                                       cs.unaligned_size, 0, 3, unaligned_size);

   uint32_t gx = DIV_ROUND_UP(invocations_x, MAX2(shader->info.cs.local_size[0], 1u));
   uint32_t gy = DIV_ROUND_UP(invocations_y, MAX2(shader->info.cs.local_size[1], 1u));
   uint32_t gz = DIV_ROUND_UP(invocations_z, MAX2(shader->info.cs.local_size[2], 1u));
   nvk_CmdDispatchBase(commandBuffer, 0, 0, 0, gx, gy, gz);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdDispatchBase(VkCommandBuffer commandBuffer,
                    uint32_t baseGroupX,
                    uint32_t baseGroupY,
                    uint32_t baseGroupZ,
                    uint32_t groupCountX,
                    uint32_t groupCountY,
                    uint32_t groupCountZ)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);

   uint32_t base_workgroup[3] = { baseGroupX, baseGroupY, baseGroupZ };
   uint32_t global_size[3] = { groupCountX, groupCountY, groupCountZ };
   nvk_flush_compute_state(cmd, base_workgroup, global_size);

#ifdef __APPLE__
   if (unlikely(diag_cs_on()) &&
       ((groupCountX == 216u && groupCountY == 140u) ||
        (groupCountX == 54u && groupCountY == 35u) ||
        (groupCountX == 67u && groupCountY == 43u))) {
      const struct nvk_shader *sh = cmd->state.cs.shader;
      const uint64_t addr = sh ? sh->upload_addr : 0ULL;
      static uint64_t s_seen_addrs[64];
      static uint32_t s_seen_cnt = 0;
      bool dup = false;
      const uint32_t n = __atomic_load_n(&s_seen_cnt, __ATOMIC_RELAXED);
      for (uint32_t i = 0; i < n && i < 64u; i++) {
         if (s_seen_addrs[i] == addr) { dup = true; break; }
      }
      if (!dup && n < 64u) {
         uint32_t idx = __atomic_fetch_add(&s_seen_cnt, 1u, __ATOMIC_RELAXED);
         if (idx < 64u) {
            s_seen_addrs[idx] = addr;
            uint32_t qfam = cmd->vk.pool ? cmd->vk.pool->queue_family_index : 99u;
            fprintf(stderr,
                    "[cs-diag #%u] qfam=%u groups=%ux%ux%u local=%ux%ux%u "
                    "slm=%u crs=%u smem=%u gpr=%u warps=%u code=%u addr=0x%llx\n",
                    idx, qfam, groupCountX, groupCountY, groupCountZ,
                    sh ? sh->info.cs.local_size[0] : 0u,
                    sh ? sh->info.cs.local_size[1] : 0u,
                    sh ? sh->info.cs.local_size[2] : 0u,
                    sh ? sh->info.slm_size : 0u,
                    sh ? sh->info.crs_size : 0u,
                    sh ? sh->info.cs.smem_size : 0u,
                    sh ? (uint32_t)sh->info.num_gprs : 0u,
                    sh ? (uint32_t)sh->info.max_warps_per_sm : 0u,
                    sh ? sh->code_size : 0u,
                    (unsigned long long)addr);
            fflush(stderr);
         }
      }
   }
#endif

   uint64_t qmd_addr = 0;
   VkResult result = nvk_cmd_flush_cs_qmd(cmd, &cmd->state, global_size,
                                          &qmd_addr, NULL);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   /* Only emit this if we have a compute shader invocations query */
   if (cmd->state.cs.active_compute_invocations_query ||
       cmd->state.inherited_pipeline_statistics &
          VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT) {
      const uint32_t local_size = nvk_compute_local_size(cmd);

      struct nv_push *p = nvk_cmd_buffer_push(cmd, 5);
      if (nvk_cmd_buffer_compute_cls(cmd) >= AMPERE_COMPUTE_B)
         P_1INC(p, NVC7C0, CALL_MME_MACRO(NVK_MME_ADD_CS_INVOCATIONS));
      else
         P_1INC(p, NV9097, CALL_MME_MACRO(NVK_MME_ADD_CS_INVOCATIONS));
      P_INLINE_DATA(p, groupCountX);
      P_INLINE_DATA(p, groupCountY);
      P_INLINE_DATA(p, groupCountZ);
      P_INLINE_DATA(p, local_size);
   }

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 4);
   P_MTHD(p, NVA0C0, SEND_PCAS_A);
   P_NVA0C0_SEND_PCAS_A(p, qmd_addr >> 8);

   if (nvk_cmd_buffer_compute_cls(cmd) <= TURING_COMPUTE_A) {
      P_IMMD(p, NVA0C0, SEND_SIGNALING_PCAS_B, {
            .invalidate = INVALIDATE_TRUE,
            .schedule = SCHEDULE_TRUE
      });
   } else {
      P_IMMD(p, NVC6C0, SEND_SIGNALING_PCAS2_B,
             PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
   }
}

void
nvk_cmd_dispatch_with_root(struct nvk_cmd_buffer *cmd,
                           struct nvk_shader *shader,
                           const void *root,
                           size_t root_size,
                           uint32_t groupCountX,
                           uint32_t groupCountY,
                           uint32_t groupCountZ)
{
   nvk_cmd_ensure_compute_begin(cmd);

   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);

   uint32_t group_count[3] = { groupCountX, groupCountY, groupCountZ };

   uint64_t qmd_addr;
   VkResult result = nvk_cmd_upload_qmd(cmd, shader, NULL,
                                        root, root_size,
                                        group_count,
                                        &qmd_addr, NULL);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   if (shader != NULL) {
      nvk_device_ensure_slm(dev, shader->info.slm_size,
                                 shader->info.crs_size);
   }

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 8);

   /* Internal shaders don't want conditional rendering */
   P_IMMD(p, NVA0C0, SET_RENDER_ENABLE_OVERRIDE, MODE_ALWAYS_RENDER);

   P_MTHD(p, NVA0C0, SEND_PCAS_A);
   P_NVA0C0_SEND_PCAS_A(p, qmd_addr >> 8);

   if (nvk_cmd_buffer_compute_cls(cmd) <= TURING_COMPUTE_A) {
      P_IMMD(p, NVA0C0, SEND_SIGNALING_PCAS_B, {
            .invalidate = INVALIDATE_TRUE,
            .schedule = SCHEDULE_TRUE
      });
   } else {
      P_IMMD(p, NVC6C0, SEND_SIGNALING_PCAS2_B,
             PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
   }

   P_IMMD(p, NVA0C0, SET_RENDER_ENABLE_OVERRIDE, MODE_USE_RENDER_ENABLE);
}

void
nvk_cmd_dispatch_shader(struct nvk_cmd_buffer *cmd,
                        struct nvk_shader *shader,
                        const void *push_data, size_t push_size,
                        uint32_t groupCountX,
                        uint32_t groupCountY,
                        uint32_t groupCountZ)
{
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);

   struct nvk_root_descriptor_table root = {
      .cs.group_count = {
         groupCountX,
         groupCountY,
         groupCountZ,
      },
   };
   assert(push_size <= sizeof(root.push));
   memcpy(root.push, push_data, push_size);

   if (NAK_CAN_PRINTF) {
      struct nvkmd_mem *bo = (struct nvkmd_mem *)dev->printf.bo;
      root.printf_buffer_addr = bo->va->addr;
   }

   const size_t root_sz = nvk_opt_compact_cs_root_enabled()
      ? offsetof(struct nvk_root_descriptor_table, dynamic_buffers)
      : sizeof(root);
   nvk_cmd_dispatch_with_root(cmd, shader, &root, root_sz,
                              groupCountX, groupCountY, groupCountZ);
}

bool
nvk_mme_dispatch_indirect_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_MME_DISPATCH_INDIRECT");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

static bool
nvk_mme_dispatch_dma_write_enabled(void)
{
   static int cached = -1;
   if (cached < 0) {
      const char *env = getenv("NVK_MME_DISPATCH_DMA_WRITE");
      cached = (env && env[0] == '0' && env[1] == '\0') ? 0 : 1;
   }
   return cached != 0;
}

void
nvk_mme_dispatch_indirect(struct mme_builder *b)
{
   if (b->devinfo->cls_eng3d < TURING_A ||
       b->devinfo->cls_compute < AMPERE_COMPUTE_B)
      return;

   /* Load all caller-pushed params before any early exit to drain the FIFO. */
   struct mme_value64 dispatch_addr = mme_load_addr64(b);
   struct mme_value64 root_gc_addr = mme_load_addr64(b);
   struct mme_value64 qmd_grid_addr = mme_load_addr64(b);
   struct mme_value qmd_pcas = mme_load(b);
   struct mme_value launch_dma = mme_load(b);

   mme_tu104_read_fifoed(b, dispatch_addr, mme_imm(3));
   mme_free_reg64(b, dispatch_addr);

   struct mme_value gx = mme_load(b);
   struct mme_value gy = mme_load(b);
   struct mme_value gz = mme_load(b);

   mme_exit_if(b, ieq, gx, mme_zero());
   mme_exit_if(b, ieq, gy, mme_zero());
   mme_exit_if(b, ieq, gz, mme_zero());

   if (nvk_mme_dispatch_dma_write_enabled()) {
      mme_dwrite(b, mme_imm(0), gx);
      mme_dwrite(b, mme_imm(1), gy);
      mme_dwrite(b, mme_imm(2), gz);

      /* Copy #1: 3 dwords (gx, gy, gz) -> root_desc.cs.group_count */
      mme_mthd(b, 0x0550 /* SET_MME_MEM_ADDRESS_A */);
      mme_emit_addr64(b, root_gc_addr);
      mme_emit(b, mme_imm(0)); /* 0x0558 SET_MME_DATA_RAM_ADDRESS */
      mme_mthd(b, 0x0564 /* MME_DMA_WRITE */);
      mme_emit(b, mme_imm(3));

      /* Copy #2: 3 dwords (gx, gy, gz) -> QMD grid dims */
      mme_mthd(b, 0x0550 /* SET_MME_MEM_ADDRESS_A */);
      mme_emit_addr64(b, qmd_grid_addr);
      mme_emit(b, mme_imm(0)); /* 0x0558 SET_MME_DATA_RAM_ADDRESS */
      mme_mthd(b, 0x0564 /* MME_DMA_WRITE */);
      mme_emit(b, mme_imm(3));

      /* Order MME DMA writes before SEND_PCAS2 */
      mme_mthd(b, 0x0dec /* MME_DMA_WRITE_METHOD_BARRIER */);
      mme_emit(b, mme_imm(0));
   } else {
      /* Copy #1: 12 B (gx, gy, gz) -> root_desc.cs.group_count */
      mme_mthd(b, NVA0C0_LINE_LENGTH_IN);
      mme_emit(b, mme_imm(12));
      mme_emit(b, mme_imm(1));
      mme_emit_addr64(b, root_gc_addr);
      mme_mthd(b, NVA0C0_LAUNCH_DMA);
      mme_emit(b, launch_dma);
      mme_mthd(b, NVA0C0_LOAD_INLINE_DATA);
      mme_emit(b, gx);
      mme_mthd(b, NVA0C0_LOAD_INLINE_DATA);
      mme_emit(b, gy);
      mme_mthd(b, NVA0C0_LOAD_INLINE_DATA);
      mme_emit(b, gz);

      /* Copy #2: 12 B (gx, gy, gz) -> QMD grid dims */
      mme_mthd(b, NVA0C0_LINE_LENGTH_IN);
      mme_emit(b, mme_imm(12));
      mme_emit(b, mme_imm(1));
      mme_emit_addr64(b, qmd_grid_addr);
      mme_mthd(b, NVA0C0_LAUNCH_DMA);
      mme_emit(b, launch_dma);
      mme_mthd(b, NVA0C0_LOAD_INLINE_DATA);
      mme_emit(b, gx);
      mme_mthd(b, NVA0C0_LOAD_INLINE_DATA);
      mme_emit(b, gy);
      mme_mthd(b, NVA0C0_LOAD_INLINE_DATA);
      mme_emit(b, gz);
   }

   /* Launch QMD */
   mme_mthd(b, NVA0C0_SEND_PCAS_A);
   mme_emit(b, qmd_pcas);
   mme_mthd(b, NVC6C0_SEND_SIGNALING_PCAS2_B);
   mme_emit(b, mme_imm(NVC6C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_INVALIDATE_COPY_SCHEDULE));

   mme_free_reg(b, gx);
   mme_free_reg(b, gy);
   mme_free_reg(b, gz);
   mme_free_reg(b, launch_dma);
   mme_free_reg(b, qmd_pcas);
   mme_free_reg64(b, qmd_grid_addr);
   mme_free_reg64(b, root_gc_addr);
}

static void
nvk_cmd_compute_indirect_copy(struct nvk_cmd_buffer *cmd, uint64_t dst_addr,
                              uint64_t src_addr, uint32_t size,
                              bool sysmembar_disable)
{
   /* The size granuality of I2M is in byte and can support unaligned addresses.
    * We allow those cases here.
    */
   struct nv_push *p = nvk_cmd_buffer_push(cmd, 7);
   P_MTHD(p, NVA0C0, LINE_LENGTH_IN);
   P_NVA0C0_LINE_LENGTH_IN(p, size);
   P_NVA0C0_LINE_COUNT(p, 1);
   P_NVA0C0_OFFSET_OUT_UPPER(p, dst_addr >> 32);
   P_NVA0C0_OFFSET_OUT(p, dst_addr);
   P_1INC(p, NVA0C0, LAUNCH_DMA);
   P_NVA0C0_LAUNCH_DMA(p, {
      .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
      .completion_type = COMPLETION_TYPE_FLUSH_ONLY,
      .sysmembar_disable = false,
   });
   nv_push_update_count(p, DIV_ROUND_UP(size, 4));
   nvk_cmd_buffer_push_indirect(cmd, src_addr, ALIGN_POT(size, 4));
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdDispatchIndirect2KHR(VkCommandBuffer commandBuffer,
                            const VkDispatchIndirect2InfoKHR* pInfo)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   uint64_t dispatch_addr = pInfo->addressRange.address;

   /* We set these through the MME */
   uint32_t base_workgroup[3] = { 0, 0, 0 };
   uint32_t global_size[3] = { 0, 0, 0 };
   nvk_flush_compute_state(cmd, base_workgroup, global_size);

#ifdef __APPLE__
   if (unlikely(diag_cs_on())) {
      const struct nvk_shader *sh = cmd->state.cs.shader;
      if (sh && sh->info.num_gprs >= 64) {
         const uint64_t addr = sh->upload_addr;
         static uint64_t s_ind_addrs[64];
         static uint32_t s_ind_cnt = 0;
         bool dup = false;
         const uint32_t n = __atomic_load_n(&s_ind_cnt, __ATOMIC_RELAXED);
         for (uint32_t i = 0; i < n && i < 64u; i++) {
            if (s_ind_addrs[i] == addr) { dup = true; break; }
         }
         if (!dup && n < 64u) {
            uint32_t idx = __atomic_fetch_add(&s_ind_cnt, 1u, __ATOMIC_RELAXED);
            if (idx < 64u) {
               s_ind_addrs[idx] = addr;
               uint32_t qfam = cmd->vk.pool ? cmd->vk.pool->queue_family_index : 99u;
               fprintf(stderr,
                       "[cs-ind-diag #%u] qfam=%u local=%ux%ux%u "
                       "slm=%u crs=%u smem=%u gpr=%u warps=%u code=%u addr=0x%llx\n",
                       idx, qfam,
                       sh->info.cs.local_size[0],
                       sh->info.cs.local_size[1],
                       sh->info.cs.local_size[2],
                       sh->info.slm_size, sh->info.crs_size,
                       sh->info.cs.smem_size,
                       (uint32_t)sh->info.num_gprs,
                       (uint32_t)sh->info.max_warps_per_sm,
                       sh->code_size, (unsigned long long)addr);
               fflush(stderr);
            }
         }
      }
   }
#endif

   uint64_t qmd_addr = 0, root_desc_addr = 0;
   VkResult result = nvk_cmd_flush_cs_qmd(cmd, &cmd->state, global_size,
                                          &qmd_addr, &root_desc_addr);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const bool has_cs_inv_query =
      cmd->state.cs.active_compute_invocations_query ||
      (cmd->state.inherited_pipeline_statistics &
       VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT);
   const bool upload_is_vram =
      cmd->upload_mem != NULL &&
      (cmd->upload_mem->mem->flags & NVKMD_MEM_LOCAL) != 0;
   const uint64_t root_desc_group_count_addr =
      root_desc_addr +
      offsetof(struct nvk_root_descriptor_table, cs.group_count);

   struct nak_qmd_dispatch_size_layout qmd_layout =
      nak_get_qmd_dispatch_size_layout(&pdev->nvkmd->dev_info);

   assert(qmd_layout.x_start % 32 == 0 &&
          qmd_layout.x_end == qmd_layout.x_start + 32);

   /* Sanity check that we have a granuality in byte at the very least */
   assert(qmd_layout.x_start % 8 == 0 &&
          qmd_layout.x_end % 8 == 0 &&
          qmd_layout.y_start % 8 == 0 &&
          qmd_layout.y_end % 8 == 0 &&
          qmd_layout.z_start % 8 == 0 &&
          qmd_layout.z_end % 8 == 0);

   if (nvk_mme_dispatch_indirect_enabled() &&
       !has_cs_inv_query &&
       nvk_cmd_buffer_compute_cls(cmd) >= AMPERE_COMPUTE_B &&
       (nvk_cmd_buffer_queue_flags(cmd) & VK_QUEUE_GRAPHICS_BIT) &&
       qmd_layout.z_start == qmd_layout.y_start + 32) {
      static int logged_once = 0;
      if (!__atomic_exchange_n(&logged_once, 1, __ATOMIC_RELAXED)) {
         fprintf(stderr,
                 "[nvk-mme] NVK_MME_DISPATCH_INDIRECT active (upload_vram=%d)\n",
                 (int)upload_is_vram);
      }
      uint32_t launch_dma = 0;
      V_NVA0C0_LAUNCH_DMA(launch_dma, {
         .dst_memory_layout = DST_MEMORY_LAYOUT_PITCH,
         .completion_type = COMPLETION_TYPE_FLUSH_ONLY,
         .sysmembar_disable = false,
      });
      const uint64_t qmd_grid_addr = qmd_addr + qmd_layout.x_start / 8;
      struct nv_push *p = nvk_cmd_buffer_push(cmd, 9);
      P_1INC(p, NVC7C0, CALL_MME_MACRO(NVK_MME_DISPATCH_INDIRECT));
      P_INLINE_DATA(p, dispatch_addr >> 32);
      P_INLINE_DATA(p, dispatch_addr);
      P_INLINE_DATA(p, root_desc_group_count_addr >> 32);
      P_INLINE_DATA(p, root_desc_group_count_addr);
      P_INLINE_DATA(p, qmd_grid_addr >> 32);
      P_INLINE_DATA(p, qmd_grid_addr);
      P_INLINE_DATA(p, qmd_addr >> 8);
      P_INLINE_DATA(p, launch_dma);
      return;
   }

   /* First, only emit this if we have a compute shader invocations query */
   if (has_cs_inv_query) {

      /* We split the command buffer, first to load the indirect values and then
       * the local size is pushed on the new command buffer.
       * This is required for pre-Turing as we do not have enough registers to
       * have local_size come first.
       */
      struct nv_push *p = nvk_cmd_buffer_push(cmd, 1);
      if (nvk_cmd_buffer_compute_cls(cmd) >= AMPERE_COMPUTE_B)
         P_1INC(p, NVC7C0, CALL_MME_MACRO(NVK_MME_ADD_CS_INVOCATIONS));
      else
         P_1INC(p, NV9097, CALL_MME_MACRO(NVK_MME_ADD_CS_INVOCATIONS));
      nv_push_update_count(p, 4);
      nvk_cmd_buffer_push_indirect(cmd, dispatch_addr,
                                   sizeof(VkDispatchIndirectCommand));

      const uint32_t local_size = nvk_compute_local_size(cmd);
      p = nvk_cmd_buffer_push(cmd, 1);
      nv_push_raw(p, &local_size, 1);
   }

   /* Then we update the root table with the group count */
   nvk_cmd_compute_indirect_copy(cmd, root_desc_group_count_addr,
                                 dispatch_addr,
                                 sizeof(VkDispatchIndirectCommand),
                                 upload_is_vram);

   /* Now we are update the QMD */
   if (qmd_layout.z_start == qmd_layout.y_start + 32) {
      /* In case the layout is aligned to 32-bit we can do it in one copy (Turing+) */
      nvk_cmd_compute_indirect_copy(cmd, qmd_addr + qmd_layout.x_start / 8,
                                    dispatch_addr,
                                    sizeof(VkDispatchIndirectCommand),
                                    upload_is_vram);
   } else {
      /* In case the layout is not aligned to 32-bit, do partial copies */
      nvk_cmd_compute_indirect_copy(
         cmd, qmd_addr + qmd_layout.x_start / 8,
         dispatch_addr + offsetof(struct VkDispatchIndirectCommand, x),
         sizeof(uint32_t), upload_is_vram);

      nvk_cmd_compute_indirect_copy(
         cmd, qmd_addr + qmd_layout.y_start / 8,
         dispatch_addr + offsetof(struct VkDispatchIndirectCommand, y),
         sizeof(uint16_t), upload_is_vram);

      nvk_cmd_compute_indirect_copy(
         cmd, qmd_addr + qmd_layout.z_start / 8,
         dispatch_addr + offsetof(struct VkDispatchIndirectCommand, z),
         sizeof(uint16_t), upload_is_vram);
   };

   /* Finally we schedule the QMD */
   struct nv_push *p = nvk_cmd_buffer_push(cmd, 4);
   P_MTHD(p, NVA0C0, SEND_PCAS_A);
   P_NVA0C0_SEND_PCAS_A(p, qmd_addr >> 8);
   if (nvk_cmd_buffer_compute_cls(cmd) <= TURING_COMPUTE_A) {
      P_IMMD(p, NVA0C0, SEND_SIGNALING_PCAS_B, {
            .invalidate = INVALIDATE_TRUE,
            .schedule = SCHEDULE_TRUE
      });
   } else {
      P_IMMD(p, NVC6C0, SEND_SIGNALING_PCAS2_B,
             PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
   }
}

void
nvk_cmd_dispatch_rt(struct nvk_cmd_buffer *cmd,
                    struct nvk_shader *shader,
                    uint32_t groupCountX,
                    uint32_t groupCountY,
                    uint32_t groupCountZ)
{
   nvk_cmd_ensure_compute_begin(cmd);

   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   struct nvk_descriptor_state *desc = &cmd->state.rt.descriptors;

   nvk_cmd_flush_image_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   nvk_cmd_flush_sampler_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   nvk_cmd_buffer_flush_push_descriptors(cmd, desc);

   uint32_t base_workgroup[3] = { 0, 0, 0 };
   uint32_t global_size[3] = { groupCountX, groupCountY, groupCountZ };
   nvk_descriptor_state_set_root_array(cmd, desc, cs.base_group,
                                       0, 3, base_workgroup);
   nvk_descriptor_state_set_root_array(cmd, desc, cs.group_count,
                                       0, 3, global_size);

   if (NAK_CAN_PRINTF)
      nvk_cmd_buffer_flush_printf_buffer(cmd, desc);
#ifdef __APPLE__
   if (dev->diag_ttu_mem)
      nvk_descriptor_state_set_root(cmd, desc, diag_ttu_addr,
                                    dev->diag_ttu_mem->va->addr);
#endif

   STATIC_ASSERT((sizeof(desc->root) & 0xff) == 0);

   uint64_t qmd_addr = 0;
   VkResult result = nvk_cmd_upload_qmd(cmd, shader, desc,
                                        desc->root, sizeof(desc->root),
                                        global_size, &qmd_addr, NULL);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   nvk_device_ensure_slm(dev, shader->info.slm_size, shader->info.crs_size);

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 4);
   P_MTHD(p, NVA0C0, SEND_PCAS_A);
   P_NVA0C0_SEND_PCAS_A(p, qmd_addr >> 8);
   if (nvk_cmd_buffer_compute_cls(cmd) <= TURING_COMPUTE_A) {
      P_IMMD(p, NVA0C0, SEND_SIGNALING_PCAS_B, {
            .invalidate = INVALIDATE_TRUE,
            .schedule = SCHEDULE_TRUE
      });
   } else {
      P_IMMD(p, NVC6C0, SEND_SIGNALING_PCAS2_B,
             PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
   }
}

struct nvk_rt_indirect_prep_push {
   uint64_t indirect_addr;
   uint64_t root_rt_addr;
   uint64_t qmd_x_addr;
   uint64_t qmd_y_addr;
   uint64_t qmd_z_addr;
   uint32_t local_x;
   uint32_t local_y;
   uint32_t yz_is_16bit;
   uint32_t is_indirect2;
};

static struct nvk_shader *
nvk_get_rt_indirect_prep_shader(struct nvk_device *dev)
{
   if (dev->rt_indirect_prep != NULL)
      return dev->rt_indirect_prep;

   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, nak_nir_options(pdev->nak), "nvk_rt_indirect_prep");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *indirect_addr = nir_load_push_constant(
      &b, 1, 64, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, indirect_addr)));
   nir_def *root_rt_addr = nir_load_push_constant(
      &b, 1, 64, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, root_rt_addr)));
   nir_def *qmd_x_addr = nir_load_push_constant(
      &b, 1, 64, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, qmd_x_addr)));
   nir_def *qmd_y_addr = nir_load_push_constant(
      &b, 1, 64, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, qmd_y_addr)));
   nir_def *qmd_z_addr = nir_load_push_constant(
      &b, 1, 64, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, qmd_z_addr)));
   nir_def *local_x = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, local_x)));
   nir_def *local_y = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, local_y)));
   nir_def *yz_16 = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, yz_is_16bit)));
   nir_def *is_ind2 = nir_load_push_constant(
      &b, 1, 32, nir_imm_int(&b, offsetof(struct nvk_rt_indirect_prep_push, is_indirect2)));

   const uint32_t rt_base = offsetof(struct nvk_root_descriptor_table, rt);
   const uint32_t off_rgen_addr = offsetof(struct nvk_root_descriptor_table, rt.raygen_addr) - rt_base;
   const uint32_t off_miss_addr = offsetof(struct nvk_root_descriptor_table, rt.miss_addr) - rt_base;
   const uint32_t off_hit_addr = offsetof(struct nvk_root_descriptor_table, rt.hit_addr) - rt_base;
   const uint32_t off_call_addr = offsetof(struct nvk_root_descriptor_table, rt.callable_addr) - rt_base;
   const uint32_t off_miss_stride = offsetof(struct nvk_root_descriptor_table, rt.miss_stride) - rt_base;
   const uint32_t off_hit_stride = offsetof(struct nvk_root_descriptor_table, rt.hit_stride) - rt_base;
   const uint32_t off_call_stride = offsetof(struct nvk_root_descriptor_table, rt.callable_stride) - rt_base;
   const uint32_t off_launch_size = offsetof(struct nvk_root_descriptor_table, rt.launch_size) - rt_base;

   nir_variable *dims_var = nir_local_variable_create(b.impl, glsl_vector_type(GLSL_TYPE_UINT, 3), "rt_dims");
   nir_variable *rgen_ok_var = nir_local_variable_create(b.impl, glsl_bool_type(), "rt_rgen_ok");

   nir_push_if(&b, nir_ine_imm(&b, is_ind2, 0));
   {
      /* VkTraceRaysIndirectCommand2KHR (104 bytes) */
      nir_def *rgen_addr = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 0), .align_mul = 8);
      nir_def *rgen_size = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 8), .align_mul = 8);
      nir_def *rgen_valid = nir_iand(&b, nir_ine_imm(&b, rgen_addr, 0),
                                         nir_ine_imm(&b, rgen_size, 0));
      nir_store_global(&b, nir_bcsel(&b, rgen_valid, rgen_addr, nir_imm_int64(&b, 0)),
                       nir_iadd_imm(&b, root_rt_addr, off_rgen_addr), .align_mul = 8);
      nir_store_var(&b, rgen_ok_var, rgen_valid, 1);

      nir_def *miss_addr = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 16), .align_mul = 8);
      nir_def *miss_size = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 24), .align_mul = 8);
      nir_def *miss_stride = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 32), .align_mul = 8);
      nir_store_global(&b, nir_bcsel(&b, nir_ine_imm(&b, miss_size, 0), miss_addr, nir_imm_int64(&b, 0)),
                       nir_iadd_imm(&b, root_rt_addr, off_miss_addr), .align_mul = 8);
      nir_store_global(&b, nir_u2u32(&b, miss_stride),
                       nir_iadd_imm(&b, root_rt_addr, off_miss_stride), .align_mul = 4);

      nir_def *hit_addr = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 40), .align_mul = 8);
      nir_def *hit_size = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 48), .align_mul = 8);
      nir_def *hit_stride = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 56), .align_mul = 8);
      nir_store_global(&b, nir_bcsel(&b, nir_ine_imm(&b, hit_size, 0), hit_addr, nir_imm_int64(&b, 0)),
                       nir_iadd_imm(&b, root_rt_addr, off_hit_addr), .align_mul = 8);
      nir_store_global(&b, nir_u2u32(&b, hit_stride),
                       nir_iadd_imm(&b, root_rt_addr, off_hit_stride), .align_mul = 4);

      nir_def *call_addr = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 64), .align_mul = 8);
      nir_def *call_size = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 72), .align_mul = 8);
      nir_def *call_stride = nir_load_global(&b, 1, 64, nir_iadd_imm(&b, indirect_addr, 80), .align_mul = 8);
      nir_store_global(&b, nir_bcsel(&b, nir_ine_imm(&b, call_size, 0), call_addr, nir_imm_int64(&b, 0)),
                       nir_iadd_imm(&b, root_rt_addr, off_call_addr), .align_mul = 8);
      nir_store_global(&b, nir_u2u32(&b, call_stride),
                       nir_iadd_imm(&b, root_rt_addr, off_call_stride), .align_mul = 4);

      nir_def *d2 = nir_load_global(&b, 3, 32, nir_iadd_imm(&b, indirect_addr, 88), .align_mul = 4);
      nir_store_var(&b, dims_var, d2, 0x7);
   }
   nir_push_else(&b, NULL);
   {
      nir_def *d1 = nir_load_global(&b, 3, 32, indirect_addr, .align_mul = 4);
      nir_store_var(&b, dims_var, d1, 0x7);
      nir_store_var(&b, rgen_ok_var, nir_imm_true(&b), 1);
   }
   nir_pop_if(&b, NULL);

   nir_def *dims = nir_load_var(&b, dims_var);
   nir_def *rgen_ok = nir_load_var(&b, rgen_ok_var);
   nir_store_global(&b, dims, nir_iadd_imm(&b, root_rt_addr, off_launch_size), .align_mul = 4);

   nir_def *w = nir_channel(&b, dims, 0);
   nir_def *h = nir_channel(&b, dims, 1);
   nir_def *d = nir_channel(&b, dims, 2);

   nir_def *non_empty = nir_iand(&b, rgen_ok,
                        nir_iand(&b, nir_ine_imm(&b, w, 0),
                        nir_iand(&b, nir_ine_imm(&b, h, 0),
                                     nir_ine_imm(&b, d, 0))));
   nir_def *gx = nir_bcsel(&b, non_empty,
                           nir_udiv(&b, nir_iadd(&b, w, nir_iadd_imm(&b, local_x, -1)), local_x),
                           nir_imm_int(&b, 0));
   nir_def *gy = nir_bcsel(&b, non_empty,
                           nir_udiv(&b, nir_iadd(&b, h, nir_iadd_imm(&b, local_y, -1)), local_y),
                           nir_imm_int(&b, 0));
   nir_def *gz = nir_bcsel(&b, non_empty, d, nir_imm_int(&b, 0));

   nir_store_global(&b, gx, qmd_x_addr, .align_mul = 4);
   nir_push_if(&b, nir_ine_imm(&b, yz_16, 0));
   {
      nir_store_global(&b, nir_u2u16(&b, gy), qmd_y_addr, .align_mul = 2);
      nir_store_global(&b, nir_u2u16(&b, gz), qmd_z_addr, .align_mul = 2);
   }
   nir_push_else(&b, NULL);
   {
      nir_store_global(&b, gy, qmd_y_addr, .align_mul = 4);
      nir_store_global(&b, gz, qmd_z_addr, .align_mul = 4);
   }
   nir_pop_if(&b, NULL);

   VkResult result = nvk_compile_nir_shader(dev, b.shader, &dev->vk.alloc,
                                            &dev->rt_indirect_prep);
   if (result != VK_SUCCESS)
      return NULL;

   return dev->rt_indirect_prep;
}

void
nvk_cmd_dispatch_rt_indirect(struct nvk_cmd_buffer *cmd,
                             struct nvk_shader *shader,
                             uint64_t indirect_addr,
                             bool is_indirect2)
{
   nvk_cmd_ensure_compute_begin(cmd);

   struct nvk_device *dev = nvk_cmd_buffer_device(cmd);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   struct nvk_descriptor_state *desc = &cmd->state.rt.descriptors;

   struct nvk_shader *prep = nvk_get_rt_indirect_prep_shader(dev);
   if (prep == NULL) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }

   nvk_cmd_flush_image_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   nvk_cmd_flush_sampler_heap(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
   nvk_cmd_buffer_flush_push_descriptors(cmd, desc);

   uint32_t zeros[3] = { 0, 0, 0 };
   nvk_descriptor_state_set_root_array(cmd, desc, cs.base_group, 0, 3, zeros);
   nvk_descriptor_state_set_root_array(cmd, desc, cs.group_count, 0, 3, zeros);
   if (NAK_CAN_PRINTF)
      nvk_cmd_buffer_flush_printf_buffer(cmd, desc);
#ifdef __APPLE__
   if (dev->diag_ttu_mem)
      nvk_descriptor_state_set_root(cmd, desc, diag_ttu_addr,
                                    dev->diag_ttu_mem->va->addr);
#endif

   uint64_t qmd_addr = 0, root_desc_addr = 0;
   VkResult result = nvk_cmd_upload_qmd(cmd, shader, desc,
                                        desc->root, sizeof(desc->root),
                                        zeros, &qmd_addr, &root_desc_addr);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   struct nak_qmd_dispatch_size_layout qmd_layout =
      nak_get_qmd_dispatch_size_layout(&pdev->nvkmd->dev_info);
   bool yz_is_16bit = (qmd_layout.z_start != qmd_layout.y_start + 32);

   struct nvk_rt_indirect_prep_push push = {
      .indirect_addr = indirect_addr,
      .root_rt_addr = root_desc_addr +
         offsetof(struct nvk_root_descriptor_table, rt),
      .qmd_x_addr = qmd_addr + qmd_layout.x_start / 8,
      .qmd_y_addr = qmd_addr + qmd_layout.y_start / 8,
      .qmd_z_addr = qmd_addr + qmd_layout.z_start / 8,
      .local_x = MAX2(shader->info.cs.local_size[0], 1u),
      .local_y = MAX2(shader->info.cs.local_size[1], 1u),
      .yz_is_16bit = yz_is_16bit ? 1u : 0u,
      .is_indirect2 = is_indirect2 ? 1u : 0u,
   };
   nvk_cmd_dispatch_shader(cmd, prep, &push, sizeof(push), 1, 1, 1);

   nvk_device_ensure_slm(dev, shader->info.slm_size, shader->info.crs_size);

   struct nv_push *p = nvk_cmd_buffer_push(cmd, 12);
   P_IMMD(p, NVA0C0, INVALIDATE_SHADER_CACHES, {
      .data = DATA_TRUE,
      .flush_data = FLUSH_DATA_TRUE,
   });
   P_IMMD(p, NVA0C0, INVALIDATE_SHADER_CACHES_NO_WFI, {
      .global_data = GLOBAL_DATA_TRUE,
      .constant = CONSTANT_TRUE,
   });
   if (nvk_cmd_buffer_compute_cls(cmd) >= MAXWELL_COMPUTE_B)
      P_IMMD(p, NVB1C0, INVALIDATE_SKED_CACHES, 0);

   P_MTHD(p, NVA0C0, SEND_PCAS_A);
   P_NVA0C0_SEND_PCAS_A(p, qmd_addr >> 8);
   if (nvk_cmd_buffer_compute_cls(cmd) <= TURING_COMPUTE_A) {
      P_IMMD(p, NVA0C0, SEND_SIGNALING_PCAS_B, {
            .invalidate = INVALIDATE_TRUE,
            .schedule = SCHEDULE_TRUE
      });
   } else {
      P_IMMD(p, NVC6C0, SEND_SIGNALING_PCAS2_B,
             PCAS_ACTION_INVALIDATE_COPY_SCHEDULE);
   }
}
