/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_ray_tracing_pipeline implementation for Mesa NVK.
 *
 * Compiles RayGen / ClosestHit / AnyHit / Miss / Intersection / Callable
 * stages (including VK_KHR_pipeline_library links) into a monolithic compute
 * shader (local_size = 8x8x1) that executes SBT dispatch, recursive traceRay,
 * AnyHit / Intersection / ClosestHit / Miss / Callable shaders, arbitrary
 * rayPayloadEXT / hitAttributeEXT structs (in Blackwell SLM scratch), and
 * shaderRecordEXT buffers — then hands the resulting compute NIR to NVK's
 * existing descriptor lowering, BVH ray-query lowering, and NAK sm_120 backend.
 */
#include "nvk_rt_pipeline.h"

#include "nvk_cmd_buffer.h"
#include "nvk_device.h"
#include "nvk_entrypoints.h"
#include "nvk_physical_device.h"
#include "nvk_shader.h"

#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "compiler/spirv/spirv.h"
#include "util/hash_table.h"
#include "util/set.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"

#include <string.h>

static nir_def *
nvk_rt_load_root(nir_builder *b, unsigned num_components, unsigned bit_size,
                 uint32_t root_offset)
{
   return nir_ldc_nv(b, num_components, bit_size,
                     nir_imm_int(b, 0),
                     nir_imm_int(b, 0),
                     .align_mul = bit_size / 8,
                     .align_offset = 0,
                     .base = root_offset);
}

struct nvk_rt_stage_ctx {
   const struct nvk_rt_pipeline *pipeline;
   nir_shader *dst_nir;

   uint32_t depth;
   uint32_t callable_depth;
   uint32_t max_depth;
   uint32_t scratch_base;
   uint32_t caller_payload_off;
   uint32_t hit_attrib_off;

   nir_def *launch_id;
   nir_def *launch_size;
   nir_def *shader_record_ptr;

   /* Active ray traversal context (valid in CHIT, AHIT, MISS, ISECT) */
   nir_variable *rq_var;
   bool committed;
   bool is_miss;
   bool is_isect;
   nir_def *orig_origin;
   nir_def *orig_dir;
   nir_def *orig_tmin;
   nir_def *orig_tmax;
   nir_def *orig_flags;
   nir_def *orig_cull_mask;
   nir_def *hit_kind_val;
   nir_def *candidate_hit_t; /* non-NULL in AABB AnyHit */

   /* AHIT result variable (nir_var_shader_temp in dst_nir): 0=accept, 1=ignore, 2=terminate */
   nir_variable *ahit_result_var;

   /* ISECT reportIntersection context */
   nir_def *isect_ahit_id;
   nir_def *isect_hit_rec_ptr;
   uint32_t isect_cand_attrib_off;
   uint32_t isect_comm_attrib_off;
   nir_variable *comm_hit_kind_var;
};

static void
nvk_rt_inline_stage(nir_builder *b, const struct nvk_rt_stage *stage,
                    const struct nvk_rt_stage_ctx *ctx);

static void
nvk_rt_copy_scratch(nir_builder *b, uint32_t dst_off, uint32_t src_off,
                    uint32_t size_bytes)
{
   for (uint32_t off = 0; off < size_bytes; off += 4) {
      nir_def *v = nir_load_scratch(b, 1, 32, nir_imm_int(b, src_off + off),
                                    .align_mul = 4);
      nir_store_scratch(b, v, nir_imm_int(b, dst_off + off),
                        .write_mask = 1, .align_mul = 4);
   }
}

/* Strip any dead instructions after a jump we just inserted inside a block. */
static void
nvk_rt_remove_after_instr(nir_instr *after)
{
   nir_block *block = after->block;
   bool found = false;
   nir_foreach_instr_safe(instr, block) {
      if (found) {
         nir_instr_remove(instr);
      } else if (instr == after) {
         found = true;
      }
   }
}

static bool
nvk_rt_has_stage_kind(const struct nvk_rt_pipeline *pipeline,
                      mesa_shader_stage kind)
{
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      if (pipeline->stages[i].stage == kind)
         return true;
   }
   return false;
}

/* Emit a switch over all stages of `kind` in `pipeline`, matching `stage_id_def`. */
static void
nvk_rt_emit_stage_switch(nir_builder *b, const struct nvk_rt_pipeline *pipeline,
                         mesa_shader_stage kind, nir_def *stage_id_def,
                         const struct nvk_rt_stage_ctx *base_ctx)
{
   /* Stage IDs are unique. A flat sequence avoids both the fixed stage
    * cap and a control-flow nesting level per SBT candidate. */
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      const struct nvk_rt_stage *st = &pipeline->stages[i];
      if (st->stage != kind)
         continue;
      nir_push_if(b, nir_ieq_imm(b, stage_id_def, st->stage_id));
      nvk_rt_inline_stage(b, st, base_ctx);
      nir_pop_if(b, NULL);
   }
}

static void
nvk_rt_lower_execute_callable(nir_builder *b, nir_intrinsic_instr *intr,
                              const struct nvk_rt_stage_ctx *caller_ctx,
                              uint32_t next_scratch_base)
{
   /* Callable invocations are not traceRay invocations and may be reached
    * at the final trace depth. Bound cyclic inlining independently. */
   if (caller_ctx->callable_depth >= NVK_RT_MAX_RECURSION)
      return;
   if (!nvk_rt_has_stage_kind(caller_ctx->pipeline, MESA_SHADER_CALLABLE))
      return;

   nir_def *sbt_idx = intr->src[0].ssa;
   uint32_t cdata_off = nir_src_as_uint(intr->src[1]);

   nir_def *call_addr = nvk_rt_load_root(
      b, 1, 64, nvk_root_descriptor_offset(rt.callable_addr));
   nir_def *call_stride = nvk_rt_load_root(
      b, 1, 32, nvk_root_descriptor_offset(rt.callable_stride));

   nir_push_if(b, nir_ine_imm(b, call_addr, 0));
   {
      nir_def *rec_addr = nir_iadd(b, call_addr,
                                   nir_imul(b, nir_u2u64(b, sbt_idx),
                                               nir_u2u64(b, call_stride)));
      nir_def *call_id = nir_load_global(b, 1, 32, rec_addr, .align_mul = 4);
      nir_def *rec_ptr = nir_iadd_imm(b, rec_addr, NVK_RT_HANDLE_SIZE);

      struct nvk_rt_stage_ctx cctx = *caller_ctx;
      cctx.callable_depth = caller_ctx->callable_depth + 1;
      cctx.scratch_base = next_scratch_base;
      cctx.caller_payload_off = cdata_off;
      cctx.shader_record_ptr = rec_ptr;
      cctx.rq_var = NULL;
      cctx.committed = false;
      cctx.is_miss = false;
      cctx.is_isect = false;
      cctx.candidate_hit_t = NULL;

      nvk_rt_emit_stage_switch(b, caller_ctx->pipeline, MESA_SHADER_CALLABLE,
                               call_id, &cctx);
   }
   nir_pop_if(b, NULL);
}

static void
nvk_rt_lower_trace_ray(nir_builder *b, nir_intrinsic_instr *intr,
                       const struct nvk_rt_stage_ctx *caller_ctx,
                       uint32_t next_scratch_base)
{
   if (caller_ctx->depth >= caller_ctx->max_depth)
      return;

   const struct nvk_rt_pipeline *pipeline = caller_ctx->pipeline;

   nir_def *accel      = intr->src[0].ssa;
   nir_def *ray_flags  = intr->src[1].ssa;
   nir_def *cull_mask  = intr->src[2].ssa;
   nir_def *sbt_offset = intr->src[3].ssa;
   nir_def *sbt_stride = intr->src[4].ssa;
   nir_def *miss_index = intr->src[5].ssa;
   nir_def *origin     = intr->src[6].ssa;
   nir_def *tmin       = intr->src[7].ssa;
   nir_def *dir        = intr->src[8].ssa;
   nir_def *tmax       = intr->src[9].ssa;
   uint32_t payload_off = nir_src_as_uint(intr->src[10]);

   /* Allocate candidate + committed hitAttributeEXT scratch slots (32B each) */
   uint32_t cand_attrib_off = ALIGN_POT(next_scratch_base, 16);
   uint32_t comm_attrib_off = cand_attrib_off + NVK_RT_HIT_ATTRIB_SIZE;
   uint32_t child_scratch_base = comm_attrib_off + NVK_RT_HIT_ATTRIB_SIZE;
   caller_ctx->dst_nir->scratch_size =
      MAX2(caller_ctx->dst_nir->scratch_size, child_scratch_base);

   /* Create ray query local variable for NVK's existing BVH traversal pass */
   nir_variable *rq_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rt_rq");
   rq_var->data.ray_query = true;

   nir_variable *comm_hit_kind_var =
      nir_variable_create(b->shader, nir_var_shader_temp, glsl_uint_type(),
                          "rt_comm_hit_kind");
   nir_store_var(b, comm_hit_kind_var, nir_imm_int(b, 0xFE), 1);

   nir_variable *ahit_result_var =
      nir_variable_create(b->shader, nir_var_shader_temp, glsl_uint_type(),
                          "rt_ahit_res");

   /* Load SBT base addresses and strides from root descriptor table */
   nir_def *hit_addr = nvk_rt_load_root(
      b, 1, 64, nvk_root_descriptor_offset(rt.hit_addr));
   nir_def *hit_stride = nvk_rt_load_root(
      b, 1, 32, nvk_root_descriptor_offset(rt.hit_stride));
   nir_def *miss_addr = nvk_rt_load_root(
      b, 1, 64, nvk_root_descriptor_offset(rt.miss_addr));
   nir_def *miss_stride = nvk_rt_load_root(
      b, 1, 32, nvk_root_descriptor_offset(rt.miss_stride));

   /* Initialize ray query */
   {
      nir_intrinsic_instr *rq_init =
         nir_intrinsic_instr_create(b->shader, nir_intrinsic_rq_initialize);
      rq_init->src[0] = nir_src_for_ssa(&nir_build_deref_var(b, rq_var)->def);
      rq_init->src[1] = nir_src_for_ssa(accel);
      rq_init->src[2] = nir_src_for_ssa(ray_flags);
      rq_init->src[3] = nir_src_for_ssa(cull_mask);
      rq_init->src[4] = nir_src_for_ssa(origin);
      rq_init->src[5] = nir_src_for_ssa(tmin);
      rq_init->src[6] = nir_src_for_ssa(dir);
      rq_init->src[7] = nir_src_for_ssa(tmax);
      nir_builder_instr_insert(b, &rq_init->instr);
   }

   bool has_ahit  = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_ANY_HIT);
   bool has_isect = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_INTERSECTION);
   bool has_chit  = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_CLOSEST_HIT);
   bool has_miss  = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_MISS);

   /* Traversal loop: while (rq_proceed(&rq)) { handle candidate triangle / AABB } */
   nir_push_loop(b);
   {
      nir_def *proceed = nir_rq_proceed(b, 1, &nir_build_deref_var(b, rq_var)->def);
      nir_push_if(b, nir_inot(b, proceed));
      {
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);

      nir_def *cand_type = nir_rq_load(
         b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
         .ray_query_value = nir_ray_query_value_intersection_type,
         .committed = false);

      nir_def *inst_sbt = nir_rq_load(
         b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
         .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index,
         .committed = false);
      nir_def *geom_idx = nir_rq_load(
         b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
         .ray_query_value = nir_ray_query_value_intersection_geometry_index,
         .committed = false);
      nir_def *hit_idx = nir_iadd(b, nir_iadd(b, sbt_offset, inst_sbt),
                                     nir_imul(b, geom_idx, sbt_stride));
      nir_def *hit_rec_addr = nir_iadd(
         b, hit_addr, nir_imul(b, nir_u2u64(b, hit_idx), nir_u2u64(b, hit_stride)));
      nir_def *hit_rec_ptr = nir_iadd_imm(b, hit_rec_addr, NVK_RT_HANDLE_SIZE);

      /* CandidateIntersectionTriangle == 0, CandidateIntersectionAABB == 1 */
      nir_push_if(b, nir_ieq_imm(b, cand_type, 0));
      {
         /* Non-opaque triangle candidate */
         if (has_ahit) {
            nir_push_if(b, nir_ine_imm(b, hit_addr, 0));
            {
               nir_def *ahit_id = nir_load_global(
                  b, 1, 32, nir_iadd_imm(b, hit_rec_addr,
                     offsetof(struct nvk_rt_group_handle, any_hit)),
                  .align_mul = 4);

               nir_push_if(b, nir_ine_imm(b, ahit_id, 0));
               {
                  /* Populate candidate triangle barycentrics into hitAttributeEXT scratch */
                  nir_def *bary = nir_rq_load(
                     b, 2, 32, &nir_build_deref_var(b, rq_var)->def,
                     .ray_query_value = nir_ray_query_value_intersection_barycentrics,
                     .committed = false);
                  nir_store_scratch(b, bary, nir_imm_int(b, cand_attrib_off),
                                    .write_mask = 0x3, .align_mul = 4);

                  nir_def *front = nir_rq_load(
                     b, 1, 1, &nir_build_deref_var(b, rq_var)->def,
                     .ray_query_value = nir_ray_query_value_intersection_front_face,
                     .committed = false);
                  nir_def *tri_hit_kind = nir_bcsel(b, front,
                                                    nir_imm_int(b, 0xFE),
                                                    nir_imm_int(b, 0xFF));

                  nir_store_var(b, ahit_result_var, nir_imm_int(b, 0), 1);

                  struct nvk_rt_stage_ctx actx = {
                     .pipeline = pipeline,
                     .dst_nir = caller_ctx->dst_nir,
                     .depth = caller_ctx->depth + 1,
                     .callable_depth = caller_ctx->callable_depth,
                     .max_depth = caller_ctx->max_depth,
                     .scratch_base = child_scratch_base,
                     .caller_payload_off = payload_off,
                     .hit_attrib_off = cand_attrib_off,
                     .launch_id = caller_ctx->launch_id,
                     .launch_size = caller_ctx->launch_size,
                     .shader_record_ptr = hit_rec_ptr,
                     .rq_var = rq_var,
                     .committed = false,
                     .orig_origin = origin,
                     .orig_dir = dir,
                     .orig_tmin = tmin,
                     .orig_tmax = tmax,
                     .orig_flags = ray_flags,
                     .orig_cull_mask = cull_mask,
                     .hit_kind_val = tri_hit_kind,
                     .ahit_result_var = ahit_result_var,
                  };
                  nvk_rt_emit_stage_switch(b, pipeline, MESA_SHADER_ANY_HIT,
                                           ahit_id, &actx);

                  nir_def *ares = nir_load_var(b, ahit_result_var);
                  nir_push_if(b, nir_ine_imm(b, ares, 1));
                  {
                     nir_rq_confirm_intersection(b, &nir_build_deref_var(b, rq_var)->def);
                     nir_store_var(b, comm_hit_kind_var, tri_hit_kind, 1);
                  }
                  nir_pop_if(b, NULL);
                  nir_push_if(b, nir_ieq_imm(b, ares, 2));
                  {
                     nir_rq_terminate(b, &nir_build_deref_var(b, rq_var)->def);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_push_else(b, NULL);
               {
                  nir_rq_confirm_intersection(b, &nir_build_deref_var(b, rq_var)->def);
               }
               nir_pop_if(b, NULL);
            }
            nir_push_else(b, NULL);
            {
               nir_rq_confirm_intersection(b, &nir_build_deref_var(b, rq_var)->def);
            }
            nir_pop_if(b, NULL);
         } else {
            /* No AnyHit stages in pipeline: confirm non-opaque triangle directly */
            nir_rq_confirm_intersection(b, &nir_build_deref_var(b, rq_var)->def);
         }
      }
      nir_push_else(b, NULL);
      {
         /* Procedural AABB candidate */
         if (has_isect) {
            nir_push_if(b, nir_ine_imm(b, hit_addr, 0));
            {
               nir_def *isect_id = nir_load_global(
                  b, 1, 32, nir_iadd_imm(b, hit_rec_addr,
                     offsetof(struct nvk_rt_group_handle, intersection)),
                  .align_mul = 4);
               nir_def *ahit_id = nir_load_global(
                  b, 1, 32, nir_iadd_imm(b, hit_rec_addr,
                     offsetof(struct nvk_rt_group_handle, any_hit)),
                  .align_mul = 4);

               nir_push_if(b, nir_ine_imm(b, isect_id, 0));
               {
                  struct nvk_rt_stage_ctx ictx = {
                     .pipeline = pipeline,
                     .dst_nir = caller_ctx->dst_nir,
                     .depth = caller_ctx->depth + 1,
                     .callable_depth = caller_ctx->callable_depth,
                     .max_depth = caller_ctx->max_depth,
                     .scratch_base = child_scratch_base,
                     .caller_payload_off = payload_off,
                     .hit_attrib_off = cand_attrib_off,
                     .launch_id = caller_ctx->launch_id,
                     .launch_size = caller_ctx->launch_size,
                     .shader_record_ptr = hit_rec_ptr,
                     .rq_var = rq_var,
                     .committed = false,
                     .is_isect = true,
                     .orig_origin = origin,
                     .orig_dir = dir,
                     .orig_tmin = tmin,
                     .orig_tmax = tmax,
                     .orig_flags = ray_flags,
                     .orig_cull_mask = cull_mask,
                     .hit_kind_val = nir_imm_int(b, 0),
                     .ahit_result_var = ahit_result_var,
                     .isect_ahit_id = ahit_id,
                     .isect_hit_rec_ptr = hit_rec_ptr,
                     .isect_cand_attrib_off = cand_attrib_off,
                     .isect_comm_attrib_off = comm_attrib_off,
                     .comm_hit_kind_var = comm_hit_kind_var,
                  };
                  nvk_rt_emit_stage_switch(b, pipeline, MESA_SHADER_INTERSECTION,
                                           isect_id, &ictx);
               }
               nir_pop_if(b, NULL);
            }
            nir_pop_if(b, NULL);
         }
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, NULL);

   /* Post-traversal: check committed intersection type (0=None, 1=Tri, 2=AABB) */
   nir_def *comm_type = nir_rq_load(
      b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
      .ray_query_value = nir_ray_query_value_intersection_type,
      .committed = true);

   nir_push_if(b, nir_ieq_imm(b, comm_type, 0));
   {
      /* MISS */
      if (has_miss) {
         nir_push_if(b, nir_ine_imm(b, miss_addr, 0));
         {
            nir_def *miss_rec_addr = nir_iadd(
               b, miss_addr,
               nir_imul(b, nir_u2u64(b, miss_index), nir_u2u64(b, miss_stride)));
            nir_def *miss_id = nir_load_global(b, 1, 32, miss_rec_addr, .align_mul = 4);
            nir_def *miss_rec_ptr = nir_iadd_imm(b, miss_rec_addr, NVK_RT_HANDLE_SIZE);

            struct nvk_rt_stage_ctx mctx = {
               .pipeline = pipeline,
               .dst_nir = caller_ctx->dst_nir,
               .depth = caller_ctx->depth + 1,
               .callable_depth = caller_ctx->callable_depth,
               .max_depth = caller_ctx->max_depth,
               .scratch_base = child_scratch_base,
               .caller_payload_off = payload_off,
               .hit_attrib_off = comm_attrib_off,
               .launch_id = caller_ctx->launch_id,
               .launch_size = caller_ctx->launch_size,
               .shader_record_ptr = miss_rec_ptr,
               .rq_var = rq_var,
               .committed = true,
               .is_miss = true,
               .orig_origin = origin,
               .orig_dir = dir,
               .orig_tmin = tmin,
               .orig_tmax = tmax,
               .orig_flags = ray_flags,
               .orig_cull_mask = cull_mask,
               .hit_kind_val = nir_imm_int(b, 0),
            };
            nvk_rt_emit_stage_switch(b, pipeline, MESA_SHADER_MISS, miss_id, &mctx);
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_push_else(b, NULL);
   {
      /* CLOSEST HIT (unless SkipClosestHitShader ray flag is set) */
      if (has_chit) {
         nir_def *skip_chit = nir_test_mask(b, ray_flags,
                                            SpvRayFlagsSkipClosestHitShaderKHRMask);
         nir_push_if(b, nir_iand(b, nir_inot(b, skip_chit),
                                    nir_ine_imm(b, hit_addr, 0)));
         {
            /* For triangle hits, populate committed barycentrics & front/back hitKind */
            nir_push_if(b, nir_ieq_imm(b, comm_type, 1));
            {
               nir_def *bary = nir_rq_load(
                  b, 2, 32, &nir_build_deref_var(b, rq_var)->def,
                  .ray_query_value = nir_ray_query_value_intersection_barycentrics,
                  .committed = true);
               nir_store_scratch(b, bary, nir_imm_int(b, comm_attrib_off),
                                 .write_mask = 0x3, .align_mul = 4);

               nir_def *front = nir_rq_load(
                  b, 1, 1, &nir_build_deref_var(b, rq_var)->def,
                  .ray_query_value = nir_ray_query_value_intersection_front_face,
                  .committed = true);
               nir_store_var(b, comm_hit_kind_var,
                             nir_bcsel(b, front, nir_imm_int(b, 0xFE),
                                                 nir_imm_int(b, 0xFF)), 1);
            }
            nir_pop_if(b, NULL);

            nir_def *inst_sbt = nir_rq_load(
               b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
               .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index,
               .committed = true);
            nir_def *geom_idx = nir_rq_load(
               b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
               .ray_query_value = nir_ray_query_value_intersection_geometry_index,
               .committed = true);
            nir_def *hit_idx = nir_iadd(b, nir_iadd(b, sbt_offset, inst_sbt),
                                           nir_imul(b, geom_idx, sbt_stride));
            nir_def *hit_rec_addr = nir_iadd(
               b, hit_addr,
               nir_imul(b, nir_u2u64(b, hit_idx), nir_u2u64(b, hit_stride)));
            nir_def *chit_id = nir_load_global(b, 1, 32, hit_rec_addr, .align_mul = 4);
            nir_def *hit_rec_ptr = nir_iadd_imm(b, hit_rec_addr, NVK_RT_HANDLE_SIZE);

            struct nvk_rt_stage_ctx hctx = {
               .pipeline = pipeline,
               .dst_nir = caller_ctx->dst_nir,
               .depth = caller_ctx->depth + 1,
               .callable_depth = caller_ctx->callable_depth,
               .max_depth = caller_ctx->max_depth,
               .scratch_base = child_scratch_base,
               .caller_payload_off = payload_off,
               .hit_attrib_off = comm_attrib_off,
               .launch_id = caller_ctx->launch_id,
               .launch_size = caller_ctx->launch_size,
               .shader_record_ptr = hit_rec_ptr,
               .rq_var = rq_var,
               .committed = true,
               .orig_origin = origin,
               .orig_dir = dir,
               .orig_tmin = tmin,
               .orig_tmax = tmax,
               .orig_flags = ray_flags,
               .orig_cull_mask = cull_mask,
               .hit_kind_val = nir_load_var(b, comm_hit_kind_var),
            };
            nvk_rt_emit_stage_switch(b, pipeline, MESA_SHADER_CLOSEST_HIT,
                                     chit_id, &hctx);
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);
}

static void
nvk_rt_lower_report_intersection(nir_builder *b, nir_intrinsic_instr *intr,
                                 const struct nvk_rt_stage_ctx *ictx)
{
   nir_def *hit_t = intr->src[0].ssa;
   nir_def *hit_kind = intr->src[1].ssa;

   nir_variable *accepted_var =
      nir_local_variable_create(b->impl, glsl_bool_type(), "rt_report_ok");
   nir_store_var(b, accepted_var, nir_imm_false(b), 1);

   nir_def *cur_tmax = nir_rq_load(
      b, 1, 32, &nir_build_deref_var(b, ictx->rq_var)->def,
      .ray_query_value = nir_ray_query_value_intersection_t,
      .committed = true);
   nir_def *in_range = nir_iand(b, nir_fge(b, hit_t, ictx->orig_tmin),
                                   nir_fge(b, cur_tmax, hit_t));

   nir_push_if(b, in_range);
   {
      bool has_ahit = nvk_rt_has_stage_kind(ictx->pipeline, MESA_SHADER_ANY_HIT);
      if (has_ahit) {
         nir_def *aabb_opaque = nir_rq_load(
            b, 1, 1, &nir_build_deref_var(b, ictx->rq_var)->def,
            .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque,
            .committed = false);
         nir_def *run_ahit = nir_iand(b, nir_inot(b, aabb_opaque),
                                         nir_ine_imm(b, ictx->isect_ahit_id, 0));

         nir_store_var(b, ictx->ahit_result_var, nir_imm_int(b, 0), 1);
         nir_push_if(b, run_ahit);
         {
            struct nvk_rt_stage_ctx actx = *ictx;
            actx.is_isect = false;
            actx.committed = false;
            actx.hit_attrib_off = ictx->isect_cand_attrib_off;
            actx.shader_record_ptr = ictx->isect_hit_rec_ptr;
            actx.hit_kind_val = hit_kind;
            actx.candidate_hit_t = hit_t;
            nvk_rt_emit_stage_switch(b, ictx->pipeline, MESA_SHADER_ANY_HIT,
                                     ictx->isect_ahit_id, &actx);
         }
         nir_pop_if(b, NULL);

         nir_def *ares = nir_load_var(b, ictx->ahit_result_var);
         nir_push_if(b, nir_ine_imm(b, ares, 1));
         {
            nir_rq_generate_intersection(b, &nir_build_deref_var(b, ictx->rq_var)->def,
                                         hit_t);
            nvk_rt_copy_scratch(b, ictx->isect_comm_attrib_off,
                                ictx->isect_cand_attrib_off,
                                NVK_RT_HIT_ATTRIB_SIZE);
            nir_store_var(b, ictx->comm_hit_kind_var, hit_kind, 1);
            nir_store_var(b, accepted_var, nir_imm_true(b), 1);
         }
         nir_pop_if(b, NULL);
         nir_push_if(b, nir_ieq_imm(b, ares, 2));
         {
            nir_rq_terminate(b, &nir_build_deref_var(b, ictx->rq_var)->def);
         }
         nir_pop_if(b, NULL);
      } else {
         nir_rq_generate_intersection(b, &nir_build_deref_var(b, ictx->rq_var)->def,
                                      hit_t);
         nvk_rt_copy_scratch(b, ictx->isect_comm_attrib_off,
                             ictx->isect_cand_attrib_off,
                             NVK_RT_HIT_ATTRIB_SIZE);
         nir_store_var(b, ictx->comm_hit_kind_var, hit_kind, 1);
         nir_store_var(b, accepted_var, nir_imm_true(b), 1);
      }
   }
   nir_pop_if(b, NULL);

   nir_def_rewrite_uses(&intr->def, nir_load_var(b, accepted_var));
}

static bool
nvk_rt_lower_stage_sysvals_instr(nir_builder *b, nir_intrinsic_instr *intr,
                                 void *data)
{
   const struct nvk_rt_stage_ctx *ctx = data;
   nir_def *val = NULL;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_ray_launch_id:
      val = ctx->launch_id;
      break;
   case nir_intrinsic_load_ray_launch_size:
      val = ctx->launch_size;
      break;
   case nir_intrinsic_load_shader_record_ptr:
      val = ctx->shader_record_ptr ? ctx->shader_record_ptr : nir_imm_int64(b, 0);
      break;
   case nir_intrinsic_load_ray_world_origin:
      val = ctx->orig_origin;
      break;
   case nir_intrinsic_load_ray_world_direction:
      val = ctx->orig_dir;
      break;
   case nir_intrinsic_load_ray_t_min:
      val = ctx->orig_tmin;
      break;
   case nir_intrinsic_load_ray_t_max:
      if (ctx->is_miss) {
         val = ctx->orig_tmax;
      } else if (ctx->candidate_hit_t != NULL) {
         val = ctx->candidate_hit_t;
      } else {
         val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                           .ray_query_value = nir_ray_query_value_intersection_t,
                           .committed = ctx->committed || ctx->is_isect);
      }
      break;
   case nir_intrinsic_load_ray_flags:
      val = ctx->orig_flags;
      break;
   case nir_intrinsic_load_cull_mask:
      val = nir_iand_imm(b, ctx->orig_cull_mask, 0xFF);
      break;
   case nir_intrinsic_load_ray_object_origin:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_object_ray_origin,
                        .committed = ctx->committed);
      break;
   case nir_intrinsic_load_ray_object_direction:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_object_ray_direction,
                        .committed = ctx->committed);
      break;
   case nir_intrinsic_load_ray_object_to_world:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_object_to_world,
                        .committed = ctx->committed,
                        .column = nir_intrinsic_column(intr));
      break;
   case nir_intrinsic_load_ray_world_to_object:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_world_to_object,
                        .committed = ctx->committed,
                        .column = nir_intrinsic_column(intr));
      break;
   case nir_intrinsic_load_ray_geometry_index:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_geometry_index,
                        .committed = ctx->committed);
      break;
   case nir_intrinsic_load_ray_instance_custom_index:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_instance_custom_index,
                        .committed = ctx->committed);
      break;
   case nir_intrinsic_load_primitive_id:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_primitive_index,
                        .committed = ctx->committed);
      break;
   case nir_intrinsic_load_instance_id:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_instance_id,
                        .committed = ctx->committed);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      val = ctx->hit_kind_val ? ctx->hit_kind_val : nir_imm_int(b, 0xFE);
      break;
   case nir_intrinsic_load_ray_triangle_vertex_positions:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
                        .committed = ctx->committed,
                        .column = nir_intrinsic_column(intr));
      break;
   default:
      return false;
   }

   nir_def_rewrite_uses(&intr->def, val);
   nir_instr_remove(&intr->instr);
   return true;
}

static bool
is_rt_nested_call_intrinsic(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_trace_ray ||
          op == nir_intrinsic_execute_callable ||
          op == nir_intrinsic_report_ray_intersection;
}

static void
nvk_rt_inline_stage(nir_builder *b, const struct nvk_rt_stage *stage,
                    const struct nvk_rt_stage_ctx *ctx)
{
   nir_shader *s = nir_shader_clone(NULL, stage->nir);
   nir_function_impl *s_impl = nir_shader_get_entrypoint(s);

   /* Step A: Lower rayPayloadInEXT / callableDataInEXT to caller's scratch offset */
   if (nir_lower_vars_to_explicit_types(s, nir_var_shader_call_data_in,
                                        glsl_get_natural_size_align_bytes)) {
      nir_foreach_variable_with_modes(var, s, nir_var_shader_call_data_in)
         var->data.driver_location = ctx->caller_payload_off;
      nir_lower_explicit_io(s, nir_var_shader_call_data_in,
                            nir_address_format_32bit_offset);
      nir_remove_dead_variables(s, nir_var_shader_call_data_in, NULL);
   }

   /* Step B: Lower hitAttributeEXT to hit_attrib_off in scratch */
   if (nir_lower_vars_to_explicit_types(s, nir_var_ray_hit_attrib,
                                        glsl_get_natural_size_align_bytes)) {
      nir_foreach_variable_with_modes(var, s, nir_var_ray_hit_attrib) {
         var->data.mode = nir_var_shader_call_data_in;
         var->data.driver_location = ctx->hit_attrib_off;
      }
      nir_foreach_block(block, s_impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_deref) {
               nir_deref_instr *d = nir_instr_as_deref(instr);
               if (d->modes == nir_var_ray_hit_attrib)
                  d->modes = nir_var_shader_call_data_in;
            }
         }
      }
      nir_lower_explicit_io(s, nir_var_shader_call_data_in,
                            nir_address_format_32bit_offset);
      nir_remove_dead_variables(s, nir_var_shader_call_data_in, NULL);
   }

   /* Step C: Lower outgoing rayPayloadEXT / callableDataEXT to scratch slots */
   uint32_t next_scratch_base = ALIGN_POT(ctx->scratch_base, 16);
   s->scratch_size = next_scratch_base;
   if (nir_lower_vars_to_explicit_types(s, nir_var_shader_call_data_out,
                                        glsl_get_natural_size_align_bytes)) {
      next_scratch_base = ALIGN_POT(s->scratch_size, 16);
      ctx->dst_nir->scratch_size =
         MAX2(ctx->dst_nir->scratch_size, next_scratch_base);

      /* Replace payload deref operand in trace_ray/execute_callable with its scratch offset */
      nir_builder sb = nir_builder_create(s_impl);
      nir_foreach_block(block, s_impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            int src_idx = -1;
            if (intr->intrinsic == nir_intrinsic_trace_ray)
               src_idx = 10;
            else if (intr->intrinsic == nir_intrinsic_execute_callable)
               src_idx = 1;
            if (src_idx >= 0) {
               nir_deref_instr *deref = nir_def_as_deref(intr->src[src_idx].ssa);
               nir_variable *pvar = nir_deref_instr_get_variable(deref);
               sb.cursor = nir_before_instr(instr);
               nir_src_rewrite(&intr->src[src_idx],
                               nir_imm_int(&sb, pvar->data.driver_location));
            }
         }
      }
      nir_lower_explicit_io(s, nir_var_shader_call_data_out,
                            nir_address_format_32bit_offset);
      nir_remove_dead_variables(s, nir_var_shader_call_data_out, NULL);
   }

   /* Step D: Lower AnyHit ignore_ray_intersection / terminate_ray -> return */
   struct hash_table *var_remap = _mesa_pointer_hash_table_create(NULL);
   if (stage->stage == MESA_SHADER_ANY_HIT && ctx->ahit_result_var != NULL) {
      nir_variable *local_ahit_res =
         nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(),
                             "local_ahit_res");
      _mesa_hash_table_insert(var_remap, local_ahit_res, ctx->ahit_result_var);

      nir_builder sb = nir_builder_create(s_impl);
      bool had_ahit_term = false;
      nir_foreach_block(block, s_impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_ignore_ray_intersection ||
                intr->intrinsic == nir_intrinsic_terminate_ray) {
               uint32_t code =
                  (intr->intrinsic == nir_intrinsic_ignore_ray_intersection) ? 1 : 2;
               sb.cursor = nir_before_instr(instr);
               nir_store_var(&sb, local_ahit_res, nir_imm_int(&sb, code), 1);
               nir_jump(&sb, nir_jump_return);
               nir_instr *jump_instr = nir_instr_prev(instr);
               nir_instr_remove(instr);
               nvk_rt_remove_after_instr(jump_instr);
               had_ahit_term = true;
               break; /* block now terminated by jump */
            }
         }
      }
      if (had_ahit_term) {
         nir_progress(true, s_impl, nir_metadata_none);
         NIR_PASS(_, s, nir_lower_returns);
      }
   }

   /* Step E.1: Snapshot existing outer trace_ray / execute_callable / report_intersection */
   struct set *existing_calls = _mesa_pointer_set_create(NULL);
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (is_rt_nested_call_intrinsic(instr))
            _mesa_set_add(existing_calls, instr);
      }
   }

   /* Step E.2: Inline stage entrypoint into dst_nir at b->cursor */
   nir_inline_function_impl(b, nir_shader_get_entrypoint(s), NULL, var_remap);
   _mesa_hash_table_destroy(var_remap, NULL);
   ralloc_free(s);

   /* Step E.3: Immediately lower ALL stage-specific RT system values in dst_nir */
   nir_shader_intrinsics_pass(ctx->dst_nir, nvk_rt_lower_stage_sysvals_instr,
                              nir_metadata_control_flow, (void *)ctx);

   /* Step E.4: Collect only THIS stage's newly-inlined nested call intrinsics */
   struct util_dynarray new_calls = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (is_rt_nested_call_intrinsic(instr) &&
             !_mesa_set_search(existing_calls, instr)) {
            util_dynarray_append(&new_calls, instr);
         }
      }
   }
   _mesa_set_destroy(existing_calls, NULL);

   /* Step E.5: Lower each collected nested call at its exact cursor position */
   util_dynarray_foreach(&new_calls, nir_instr *, instr_ptr) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(*instr_ptr);
      nir_builder call_b = nir_builder_at(nir_before_instr(&intr->instr));

      if (intr->intrinsic == nir_intrinsic_trace_ray) {
         nvk_rt_lower_trace_ray(&call_b, intr, ctx, next_scratch_base);
      } else if (intr->intrinsic == nir_intrinsic_execute_callable) {
         nvk_rt_lower_execute_callable(&call_b, intr, ctx, next_scratch_base);
      } else if (intr->intrinsic == nir_intrinsic_report_ray_intersection) {
         nvk_rt_lower_report_intersection(&call_b, intr, ctx);
      }
      nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&new_calls);
}

static VkResult
nvk_rt_compile_monolithic(struct nvk_device *dev,
                          struct nvk_rt_pipeline *pipeline,
                          VkPipelineCreateFlags2KHR pipeline_flags,
                          const struct vk_pipeline_robustness_state *rs,
                          struct vk_pipeline_layout *layout,
                          const VkAllocationCallbacks *pAllocator)
{
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, nak_nir_options(pdev->nak), "nvk_rt_monolithic");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.use_legacy_math_rules = false;

   nir_def *launch_id = nir_load_global_invocation_id(&b, 32);
   nir_def *launch_size = nvk_rt_load_root(
      &b, 3, 32, nvk_root_descriptor_offset(rt.launch_size));

   nir_def *in_bounds = nir_ball(&b, nir_ult(&b, launch_id, launch_size));
   nir_push_if(&b, in_bounds);
   {
      nir_def *raygen_addr = nvk_rt_load_root(
         &b, 1, 64, nvk_root_descriptor_offset(rt.raygen_addr));
      nir_push_if(&b, nir_ine_imm(&b, raygen_addr, 0));
      {
         nir_def *rgen_id = nir_load_global(&b, 1, 32, raygen_addr, .align_mul = 4);
         nir_def *rgen_rec_ptr = nir_iadd_imm(&b, raygen_addr, NVK_RT_HANDLE_SIZE);

         struct nvk_rt_stage_ctx rctx = {
            .pipeline = pipeline,
            .dst_nir = b.shader,
            .depth = 0,
            .max_depth = pipeline->max_recursion_depth,
            .scratch_base = 0,
            .caller_payload_off = 0,
            .hit_attrib_off = 0,
            .launch_id = launch_id,
            .launch_size = launch_size,
            .shader_record_ptr = rgen_rec_ptr,
         };
         nvk_rt_emit_stage_switch(&b, pipeline, MESA_SHADER_RAYGEN,
                                  rgen_id, &rctx);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   NIR_PASS(_, b.shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, b.shader, nir_opt_deref);
   nir_index_ssa_defs(b.impl);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after nvk_rt_compile_monolithic");

   VkShaderCreateFlagsEXT shader_flags = 0;
   if (pipeline_flags & VK_PIPELINE_CREATE_2_DESCRIPTOR_BUFFER_BIT_EXT)
      shader_flags |= VK_SHADER_CREATE_INDIRECT_BINDABLE_BIT_EXT;

   uint32_t set_layout_count = layout ? layout->set_count : 0;
   struct vk_descriptor_set_layout *const *set_layouts =
      layout ? layout->set_layouts : NULL;

   VkResult result = nvk_compile_rt_compute_nir(
      dev, b.shader, shader_flags, rs,
      set_layout_count, set_layouts, pAllocator, &pipeline->shader);
   if (result != VK_SUCCESS)
      return result;

   /* All calls are inlined into one compute shader. Its actual local
    * memory allocation covers the complete path, including hit scratch. */
   pipeline->default_stack_size = pipeline->shader->info.slm_size;
   return VK_SUCCESS;
}

static void
nvk_rt_pipeline_destroy(struct vk_device *vk_dev,
                        struct vk_pipeline *vk_pipeline,
                        const VkAllocationCallbacks *pAllocator)
{
   struct nvk_device *dev = container_of(vk_dev, struct nvk_device, vk);
   struct nvk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct nvk_rt_pipeline, base);

   if (pipeline->shader != NULL)
      vk_shader_destroy(&dev->vk, &pipeline->shader->vk, pAllocator);

   for (uint32_t i = 0; i < pipeline->stage_count; i++)
      ralloc_free(pipeline->stages[i].nir);

   vk_free2(&dev->vk.alloc, pAllocator, pipeline->stages);
   vk_free2(&dev->vk.alloc, pAllocator, pipeline->groups);
   vk_pipeline_free(&dev->vk, pAllocator, &pipeline->base);
}

static void
nvk_rt_pipeline_cmd_bind(struct vk_command_buffer *vk_cmd,
                         struct vk_pipeline *vk_pipeline)
{
   struct nvk_cmd_buffer *cmd = container_of(vk_cmd, struct nvk_cmd_buffer, vk);
   struct nvk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct nvk_rt_pipeline, base);

   cmd->state.rt.pipeline = pipeline;
   /* Stack space is allocated at compile time as compute local memory.
    * Leave dynamic state intact across pipeline binds. */
}

static const struct vk_pipeline_ops nvk_rt_pipeline_ops = {
   .destroy = nvk_rt_pipeline_destroy,
   .cmd_bind = nvk_rt_pipeline_cmd_bind,
};

static VkResult
nvk_create_rt_pipeline(struct nvk_device *dev,
                       const VkRayTracingPipelineCreateInfoKHR *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkPipeline *pPipeline)
{
   struct nvk_physical_device *pdev = nvk_device_physical_mut(dev);
   VK_FROM_HANDLE(vk_pipeline_layout, layout, pCreateInfo->layout);

   const VkPipelineCreateFlags2KHR pipeline_flags =
      vk_rt_pipeline_create_flags(pCreateInfo);
   const bool is_library =
      (pipeline_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;

   if (pCreateInfo->maxPipelineRayRecursionDepth > NVK_RT_MAX_RECURSION)
      return vk_error(dev, VK_ERROR_FEATURE_NOT_PRESENT);

   struct nvk_rt_pipeline *pipeline =
      vk_pipeline_zalloc(&dev->vk, &nvk_rt_pipeline_ops,
                         VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                         pipeline_flags, pAllocator, sizeof(*pipeline));
   if (pipeline == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pipeline->base.stages = NVK_SHADER_STAGE_RT_BITS;
   pipeline->max_recursion_depth = pCreateInfo->maxPipelineRayRecursionDepth;

   struct vk_pipeline_robustness_state rs;
   vk_pipeline_robustness_state_fill(&dev->vk.robustness_state, &rs,
                                     pCreateInfo->pNext, NULL);

   /* Count total stages & groups (own + linked libraries) */
   uint32_t total_stages = pCreateInfo->stageCount;
   uint32_t total_groups = pCreateInfo->groupCount;
   if (pCreateInfo->pLibraryInfo != NULL) {
      for (uint32_t i = 0; i < pCreateInfo->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(nvk_rt_pipeline, lib,
                        pCreateInfo->pLibraryInfo->pLibraries[i]);
         if (lib->stage_count > UINT32_MAX - total_stages ||
             lib->group_count > UINT32_MAX - total_groups) {
            nvk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         total_stages += lib->stage_count;
         total_groups += lib->group_count;
         pipeline->max_recursion_depth = MAX2(pipeline->max_recursion_depth,
                                              lib->max_recursion_depth);
      }
   }

   if (total_stages > 0) {
      pipeline->stages = vk_zalloc2(&dev->vk.alloc, pAllocator,
                                    total_stages * sizeof(*pipeline->stages), 8,
                                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (pipeline->stages == NULL) {
         nvk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }
   if (total_groups > 0) {
      pipeline->groups = vk_zalloc2(&dev->vk.alloc, pAllocator,
                                    total_groups * sizeof(*pipeline->groups), 8,
                                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (pipeline->groups == NULL) {
         nvk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   /* Parse own stages to NIR */
   const struct spirv_to_nir_options spirv_opts =
      nvk_rt_get_spirv_options(pdev, &rs);
   const nir_shader_compiler_options *nir_opts = nak_nir_options(pdev->nak);

   uint32_t *own_stage_ids = NULL;
   if (pCreateInfo->stageCount > 0) {
      own_stage_ids = vk_zalloc(&dev->vk.alloc,
                                pCreateInfo->stageCount * sizeof(*own_stage_ids), 4,
                                VK_SYSTEM_ALLOCATION_SCOPE_COMMAND);
      if (own_stage_ids == NULL) {
         nvk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
   }

   for (uint32_t i = 0; i < pCreateInfo->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *sinfo = &pCreateInfo->pStages[i];
      nir_shader *nir = NULL;
      VkResult res = vk_pipeline_shader_stage_to_nir(
         &dev->vk, pipeline_flags, sinfo, &spirv_opts, nir_opts, NULL, &nir);
      if (res != VK_SUCCESS) {
         vk_free(&dev->vk.alloc, own_stage_ids);
         nvk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return res;
      }

      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_constant,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_opt_deref);

      uint32_t sid = p_atomic_inc_return(&dev->rt_stage_id_alloc);
      own_stage_ids[i] = sid;
      pipeline->stages[pipeline->stage_count++] = (struct nvk_rt_stage) {
         .stage = vk_to_mesa_shader_stage(sinfo->stage),
         .stage_id = sid,
         .nir = nir,
      };
   }

   /* Build own shader groups first (per Vulkan spec group ordering) */
   for (uint32_t i = 0; i < pCreateInfo->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *ginfo = &pCreateInfo->pGroups[i];
      struct nvk_rt_group *g = &pipeline->groups[pipeline->group_count++];
      g->type = ginfo->type;
      g->handle.group_id = pipeline->group_count;

      if (ginfo->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR) {
         if (ginfo->generalShader != VK_SHADER_UNUSED_KHR &&
             ginfo->generalShader < pCreateInfo->stageCount) {
            g->handle.general_or_chit = own_stage_ids[ginfo->generalShader];
         }
      } else {
         if (ginfo->closestHitShader != VK_SHADER_UNUSED_KHR &&
             ginfo->closestHitShader < pCreateInfo->stageCount) {
            g->handle.general_or_chit = own_stage_ids[ginfo->closestHitShader];
         }
         if (ginfo->anyHitShader != VK_SHADER_UNUSED_KHR &&
             ginfo->anyHitShader < pCreateInfo->stageCount) {
            g->handle.any_hit = own_stage_ids[ginfo->anyHitShader];
         }
         if (ginfo->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR) {
            g->handle.flags |= NVK_RT_GROUP_FLAG_PROCEDURAL;
            if (ginfo->intersectionShader != VK_SHADER_UNUSED_KHR &&
                ginfo->intersectionShader < pCreateInfo->stageCount) {
               g->handle.intersection = own_stage_ids[ginfo->intersectionShader];
            }
         }
      }
   }
   vk_free(&dev->vk.alloc, own_stage_ids);

   /* Append stages and groups from linked libraries (preserving global stage_ids) */
   if (pCreateInfo->pLibraryInfo != NULL) {
      for (uint32_t i = 0; i < pCreateInfo->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(nvk_rt_pipeline, lib,
                        pCreateInfo->pLibraryInfo->pLibraries[i]);
         for (uint32_t s = 0; s < lib->stage_count; s++) {
            /* Two libraries may share a dependency. Preserve every SBT
             * group below, but emit a given stage ID exactly once. */
            bool seen = false;
            for (uint32_t j = 0; j < pipeline->stage_count && !seen; j++)
               seen = pipeline->stages[j].stage_id == lib->stages[s].stage_id;
            if (seen)
               continue;
            nir_shader *nir = nir_shader_clone(NULL, lib->stages[s].nir);
            if (!nir) {
               nvk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
               return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            }
            pipeline->stages[pipeline->stage_count++] = (struct nvk_rt_stage) {
               .stage = lib->stages[s].stage,
               .stage_id = lib->stages[s].stage_id,
               .nir = nir,
            };
         }
         for (uint32_t g = 0; g < lib->group_count; g++) {
            pipeline->groups[pipeline->group_count++] = lib->groups[g];
         }
      }
   }

   if (!is_library) {
      VkResult res = nvk_rt_compile_monolithic(dev, pipeline, pipeline_flags,
                                               &rs, layout, pAllocator);
      if (res != VK_SUCCESS) {
         nvk_rt_pipeline_destroy(&dev->vk, &pipeline->base, pAllocator);
         return res;
      }
   }

   *pPipeline = nvk_rt_pipeline_to_handle(pipeline);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateRayTracingPipelinesKHR(
   VkDevice _device,
   VkDeferredOperationKHR deferredOperation,
   VkPipelineCache pipelineCache,
   uint32_t createInfoCount,
   const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
   const VkAllocationCallbacks *pAllocator,
   VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   VkResult result = VK_SUCCESS;

   memset(pPipelines, 0, createInfoCount * sizeof(*pPipelines));

   for (uint32_t i = 0; i < createInfoCount; i++) {
      VkResult r = nvk_create_rt_pipeline(dev, &pCreateInfos[i],
                                          pAllocator, &pPipelines[i]);
      if (r != VK_SUCCESS) {
         result = r;
         pPipelines[i] = VK_NULL_HANDLE;
         if (!(vk_rt_pipeline_create_flags(&pCreateInfos[i]) &
               VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR))
            continue;
         break;
      }
   }

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetRayTracingShaderGroupHandlesKHR(
   VkDevice device,
   VkPipeline _pipeline,
   uint32_t firstGroup,
   uint32_t groupCount,
   size_t dataSize,
   void *pData)
{
   VK_FROM_HANDLE(nvk_rt_pipeline, pipeline, _pipeline);

   if (firstGroup > pipeline->group_count ||
       groupCount > pipeline->group_count - firstGroup ||
       dataSize < (size_t)groupCount * NVK_RT_HANDLE_SIZE)
      return VK_ERROR_UNKNOWN;

   uint8_t *dst = pData;
   for (uint32_t i = 0; i < groupCount; i++) {
      memcpy(dst + i * NVK_RT_HANDLE_SIZE,
             &pipeline->groups[firstGroup + i].handle,
             NVK_RT_HANDLE_SIZE);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
   VkDevice device,
   VkPipeline pipeline,
   uint32_t firstGroup,
   uint32_t groupCount,
   size_t dataSize,
   void *pData)
{
   return nvk_GetRayTracingShaderGroupHandlesKHR(device, pipeline, firstGroup,
                                                 groupCount, dataSize, pData);
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
nvk_GetRayTracingShaderGroupStackSizeKHR(
   VkDevice device,
   VkPipeline _pipeline,
   uint32_t group,
   VkShaderGroupShaderKHR groupShader)
{
   VK_FROM_HANDLE(nvk_rt_pipeline, pipeline, _pipeline);
   if (group >= pipeline->group_count)
      return 0;

   const struct nvk_rt_group_handle *h = &pipeline->groups[group].handle;
   uint32_t id;
   switch (groupShader) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR: id = h->general_or_chit; break;
   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR: id = h->any_hit; break;
   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR: id = h->intersection; break;
   default: return 0;
   }
   if (!id)
      return 0;
   if (pipeline->shader)
      return pipeline->default_stack_size;
   for (unsigned i = 0; i < pipeline->stage_count; i++)
      if (pipeline->stages[i].stage_id == id)
         return pipeline->stages[i].nir->scratch_size;
   return 0;
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdSetRayTracingPipelineStackSizeKHR(
   VkCommandBuffer commandBuffer,
   uint32_t pipelineStackSize)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   cmd->state.rt.stack_size = pipelineStackSize;
}

static void
nvk_rt_set_sbt_root(struct nvk_cmd_buffer *cmd,
                    const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
                    const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
                    const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
                    const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
                    uint32_t width, uint32_t height, uint32_t depth)
{
   struct nvk_descriptor_state *desc = &cmd->state.rt.descriptors;

   uint64_t rgen_addr = (pRaygenShaderBindingTable && pRaygenShaderBindingTable->size > 0)
                           ? pRaygenShaderBindingTable->deviceAddress : 0;
   uint64_t miss_addr = (pMissShaderBindingTable && pMissShaderBindingTable->size > 0)
                           ? pMissShaderBindingTable->deviceAddress : 0;
   uint64_t hit_addr  = (pHitShaderBindingTable && pHitShaderBindingTable->size > 0)
                           ? pHitShaderBindingTable->deviceAddress : 0;
   uint64_t call_addr = (pCallableShaderBindingTable && pCallableShaderBindingTable->size > 0)
                           ? pCallableShaderBindingTable->deviceAddress : 0;

   uint32_t miss_stride = pMissShaderBindingTable ? (uint32_t)pMissShaderBindingTable->stride : 0;
   uint32_t hit_stride  = pHitShaderBindingTable ? (uint32_t)pHitShaderBindingTable->stride : 0;
   uint32_t call_stride = pCallableShaderBindingTable ? (uint32_t)pCallableShaderBindingTable->stride : 0;

   uint32_t launch_size[3] = { width, height, depth };

   nvk_descriptor_state_set_root(cmd, desc, rt.raygen_addr, rgen_addr);
   nvk_descriptor_state_set_root(cmd, desc, rt.miss_addr, miss_addr);
   nvk_descriptor_state_set_root(cmd, desc, rt.hit_addr, hit_addr);
   nvk_descriptor_state_set_root(cmd, desc, rt.callable_addr, call_addr);
   nvk_descriptor_state_set_root(cmd, desc, rt.miss_stride, miss_stride);
   nvk_descriptor_state_set_root(cmd, desc, rt.hit_stride, hit_stride);
   nvk_descriptor_state_set_root(cmd, desc, rt.callable_stride, call_stride);
   nvk_descriptor_state_set_root_array(cmd, desc, rt.launch_size, 0, 3, launch_size);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdTraceRaysKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   uint32_t width,
   uint32_t height,
   uint32_t depth)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_rt_pipeline *pipeline = cmd->state.rt.pipeline;

   if (pipeline == NULL || pipeline->shader == NULL ||
       width == 0 || height == 0 || depth == 0)
      return;

   nvk_rt_set_sbt_root(cmd, pRaygenShaderBindingTable, pMissShaderBindingTable,
                       pHitShaderBindingTable, pCallableShaderBindingTable,
                       width, height, depth);

   uint32_t lx = MAX2(pipeline->shader->info.cs.local_size[0], 1u);
   uint32_t ly = MAX2(pipeline->shader->info.cs.local_size[1], 1u);
   uint32_t gx = DIV_ROUND_UP(width, lx);
   uint32_t gy = DIV_ROUND_UP(height, ly);

   nvk_cmd_dispatch_rt(cmd, pipeline->shader, gx, gy, depth);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdTraceRaysIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_rt_pipeline *pipeline = cmd->state.rt.pipeline;

   if (pipeline == NULL || pipeline->shader == NULL)
      return;

   nvk_rt_set_sbt_root(cmd, pRaygenShaderBindingTable, pMissShaderBindingTable,
                       pHitShaderBindingTable, pCallableShaderBindingTable,
                       0, 0, 0);

   nvk_cmd_dispatch_rt_indirect(cmd, pipeline->shader, indirectDeviceAddress);
}
