/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_ray_tracing_pipeline + VK_KHR_ray_tracing_maintenance1 for Mesa NVK.
 *
 * Uses NIR's nir_lower_shader_calls() continuation-passing-style (CPS) lowering
 * to compile RayGen / ClosestHit / Miss / Callable stages into a flat
 * state-machine dispatch loop with a single shared BVH traversal handler
 * (inlining AnyHit / Intersection once inside traversal).  This gives O(stages)
 * code size and compile time regardless of maxPipelineRayRecursionDepth while
 * preserving full recursive traceRayEXT / executeCallableEXT, arbitrary
 * rayPayloadEXT / hitAttributeEXT, CullMaskKHR, shaderRecordEXT, and
 * VK_KHR_pipeline_library linking on Blackwell (sm_120).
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

/* Dispatch ID partitioning (32-bit, preserves 32-byte SBT handle layout):
 *   0                   : terminate CPS dispatch loop
 *   1 .. 0x7FFFFFFEu    : stage entry IDs (dev->rt_stage_id_alloc)
 *   0x7FFFFFFFu         : single shared BVH traversal state
 *   0x80000000u + k     : pipeline-local CPS continuation resume IDs
 */
#define NVK_RT_SHADER_ID_END        0u
#define NVK_RT_SHADER_ID_TRAVERSAL  0x7FFFFFFFu
#define NVK_RT_SHADER_ID_RESUME_BIT 0x80000000u

/* Fixed per-lane SLM scratch layout:
 *   [0 .. 32)  : candidate hitAttributeEXT (AnyHit / Intersection)
 *   [32 .. 64) : committed hitAttributeEXT (written on accept, read by CHIT)
 *   [64 .. N)  : dynamic CPS continuation stack (stack_ptr starts at 64)
 */
#define NVK_RT_SCRATCH_CAND_ATTRIB_OFF 0u
#define NVK_RT_SCRATCH_COMM_ATTRIB_OFF NVK_RT_HIT_ATTRIB_SIZE
#define NVK_RT_SCRATCH_FRAME_BASE      (NVK_RT_HIT_ATTRIB_SIZE * 2u)
#define NVK_RT_CALL_LINK_SIZE          16u

/* Internal load_scratch_base_ptr(.base = N) tags used before final inlining */
#define NVK_RT_BASE_STACK_PTR          1u
#define NVK_RT_BASE_PAYLOAD_PTR        2u
#define NVK_RT_BASE_COMM_ATTRIB        3u
#define NVK_RT_BASE_CAND_ATTRIB        4u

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

static bool
nvk_rt_is_call_intrinsic(const nir_instr *instr)
{
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
   return op == nir_intrinsic_trace_ray ||
          op == nir_intrinsic_execute_callable;
}

static bool
nvk_rt_shader_has_calls(const nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (nvk_rt_is_call_intrinsic(instr))
               return true;
         }
      }
   }
   return false;
}

static bool
nvk_rt_shader_has_var_mode(const nir_shader *s, nir_variable_mode mode)
{
   nir_foreach_variable_with_modes(var, s, mode) {
      (void)var;
      return true;
   }
   return false;
}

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

static void
nvk_rt_copy_scratch_fixed(nir_builder *b, uint32_t dst_off, uint32_t src_off,
                          uint32_t size_bytes)
{
   for (uint32_t off = 0; off < size_bytes; off += 4) {
      nir_def *v = nir_load_scratch(b, 1, 32, nir_imm_int(b, src_off + off),
                                    .align_mul = 4);
      nir_store_scratch(b, v, nir_imm_int(b, dst_off + off),
                        .write_mask = 1, .align_mul = 4);
   }
}

static bool
nvk_rt_offset_has_base_ptr(const nir_def *d, unsigned depth)
{
   if (d == NULL || depth >= 6)
      return false;
   const nir_instr *parent = nir_def_instr(d);
   if (parent->type == nir_instr_type_intrinsic) {
      return nir_instr_as_intrinsic(parent)->intrinsic ==
             nir_intrinsic_load_scratch_base_ptr;
   }
   if (parent->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(parent);
      unsigned nsrcs = nir_op_infos[alu->op].num_inputs;
      for (unsigned k = 0; k < nsrcs; k++) {
         if (nvk_rt_offset_has_base_ptr(alu->src[k].src.ssa, depth + 1))
            return true;
      }
   }
   return false;
}

/* Rebase any untagged scratch load/store offset by `base_tag`
 * (load_scratch_base_ptr), including dynamic array indexing offsets. */
static bool
nvk_rt_rebase_scratch_instr(nir_builder *b, nir_intrinsic_instr *intr,
                            void *data)
{
   const uint32_t base_tag = *(const uint32_t *)data;
   int off_src_idx = -1;
   if (intr->intrinsic == nir_intrinsic_load_scratch)
      off_src_idx = 0;
   else if (intr->intrinsic == nir_intrinsic_store_scratch)
      off_src_idx = 1;
   else
      return false;

   if (nvk_rt_offset_has_base_ptr(intr->src[off_src_idx].ssa, 0))
      return false;

   b->cursor = nir_before_instr(&intr->instr);
   nir_def *base = nir_load_scratch_base_ptr(b, 1, 32, base_tag);
   nir_def *new_off = nir_iadd(b, base, intr->src[off_src_idx].ssa);
   nir_src_rewrite(&intr->src[off_src_idx], new_off);
   return true;
}

static void
nvk_rt_rebase_untagged_scratch(nir_shader *s, uint32_t base_tag)
{
   nir_shader_intrinsics_pass(s, nvk_rt_rebase_scratch_instr,
                              nir_metadata_control_flow, &base_tag);
}

/* State variables owned by the monolithic CPS dispatch loop. */
struct nvk_rt_cps_vars {
   nir_variable *next_id;
   nir_variable *stack_ptr;
   nir_variable *payload_ptr;
   nir_variable *packed_depth;
   nir_variable *shader_rec_ptr;

   /* Active ray params (written by rt_trace_ray, read by traversal/CHIT/MISS) */
   nir_variable *ray_accel;
   nir_variable *ray_flags;
   nir_variable *ray_cull_mask;
   nir_variable *ray_sbt_offset;
   nir_variable *ray_sbt_stride;
   nir_variable *ray_miss_idx;
   nir_variable *ray_origin;
   nir_variable *ray_tmin;
   nir_variable *ray_dir;
   nir_variable *ray_tmax;

   /* Post-traversal hit ABI registers (written by traversal, read by CHIT) */
   nir_variable *hit_t;
   nir_variable *hit_kind;
   nir_variable *prim_id;
   nir_variable *geom_idx;
   nir_variable *inst_custom_idx;
   nir_variable *inst_id;
   nir_variable *obj_origin;
   nir_variable *obj_dir;
   nir_variable *otw_col[3];
   nir_variable *wto_col[3];
   nir_variable *tri_vtx[3];

   /* Which optional hit attributes are actually read by any CHIT stage */
   bool needs_obj_ray;
   bool needs_otw;
   bool needs_wto;
   bool needs_tri_vtx;
   bool needs_geom_idx;
   bool needs_inst_custom_idx;
   bool needs_prim_id;
   bool needs_inst_id;
   bool needs_hit_kind;
   bool needs_hit_t;
};

struct nvk_rt_cps_part {
   uint32_t dispatch_id;
   mesa_shader_stage stage;
   uint32_t frame_base_size;
   bool is_resume;
   nir_shader *nir;
};

static bool
nvk_rt_is_entry_invariant_sysval(nir_intrinsic_op op)
{
   switch (op) {
   case nir_intrinsic_load_shader_record_ptr:
   case nir_intrinsic_load_ray_world_origin:
   case nir_intrinsic_load_ray_world_direction:
   case nir_intrinsic_load_ray_t_min:
   case nir_intrinsic_load_ray_t_max:
   case nir_intrinsic_load_ray_flags:
   case nir_intrinsic_load_cull_mask:
   case nir_intrinsic_load_ray_object_origin:
   case nir_intrinsic_load_ray_object_direction:
   case nir_intrinsic_load_ray_object_to_world:
   case nir_intrinsic_load_ray_world_to_object:
   case nir_intrinsic_load_ray_geometry_index:
   case nir_intrinsic_load_ray_instance_custom_index:
   case nir_intrinsic_load_primitive_id:
   case nir_intrinsic_load_instance_id:
   case nir_intrinsic_load_ray_hit_kind:
   case nir_intrinsic_load_ray_triangle_vertex_positions:
      return true;
   default:
      return false;
   }
}

/* Hoist entry-invariant RT sysvals to the top of entrypoint so
 * nir_lower_shader_calls reads them strictly in the entry part and spills
 * only live components across nested calls. */
static void
nvk_rt_hoist_entry_sysvals(nir_shader *s)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   nir_block *entry = nir_start_block(impl);
   struct util_dynarray to_move = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (nvk_rt_is_entry_invariant_sysval(intr->intrinsic))
            util_dynarray_append(&to_move, instr);
      }
   }

   const bool progress = util_dynarray_num_elements(&to_move, nir_instr *) > 0;
   /* Remove all first, then insert in order at the top of entry so even
    * sysval loads appearing AFTER a call in the entry block precede all calls. */
   util_dynarray_foreach(&to_move, nir_instr *, ip) {
      nir_instr_remove(*ip);
   }
   util_dynarray_foreach(&to_move, nir_instr *, ip) {
      nir_instr_insert(nir_before_block_after_phis(entry), *ip);
   }
   util_dynarray_fini(&to_move);
   if (progress)
      nir_progress(true, impl, nir_metadata_control_flow);
}

static void
nvk_rt_scan_hit_attribs(const struct nvk_rt_pipeline *pipeline,
                        struct nvk_rt_cps_vars *v)
{
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      const struct nvk_rt_stage *st = &pipeline->stages[i];
      if (st->stage != MESA_SHADER_CLOSEST_HIT)
         continue;
      nir_foreach_function_impl(impl, st->nir) {
         nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               switch (nir_instr_as_intrinsic(instr)->intrinsic) {
               case nir_intrinsic_load_ray_t_max:
                  v->needs_hit_t = true;
                  break;
               case nir_intrinsic_load_ray_hit_kind:
                  v->needs_hit_kind = true;
                  break;
               case nir_intrinsic_load_ray_object_origin:
               case nir_intrinsic_load_ray_object_direction:
                  v->needs_obj_ray = true;
                  break;
               case nir_intrinsic_load_ray_object_to_world:
                  v->needs_otw = true;
                  break;
               case nir_intrinsic_load_ray_world_to_object:
                  v->needs_wto = true;
                  break;
               case nir_intrinsic_load_ray_triangle_vertex_positions:
                  v->needs_tri_vtx = true;
                  break;
               case nir_intrinsic_load_ray_geometry_index:
                  v->needs_geom_idx = true;
                  break;
               case nir_intrinsic_load_ray_instance_custom_index:
                  v->needs_inst_custom_idx = true;
                  break;
               case nir_intrinsic_load_primitive_id:
                  v->needs_prim_id = true;
                  break;
               case nir_intrinsic_load_instance_id:
                  v->needs_inst_id = true;
                  break;
               default:
                  break;
               }
            }
         }
      }
   }
}

static void
nvk_rt_init_cps_vars(nir_builder *b, struct nvk_rt_cps_vars *v)
{
   nir_shader *s = b->shader;
   v->next_id        = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_next_id");
   v->stack_ptr      = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_stack_ptr");
   v->payload_ptr    = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_payload_ptr");
   v->packed_depth   = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_packed_depth");
   v->shader_rec_ptr = nir_variable_create(s, nir_var_shader_temp, glsl_uint64_t_type(), "rt_shader_rec_ptr");

   v->ray_accel      = nir_variable_create(s, nir_var_shader_temp, glsl_uint64_t_type(), "rt_ray_accel");
   v->ray_flags      = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_ray_flags");
   v->ray_cull_mask  = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_ray_cull_mask");
   v->ray_sbt_offset = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_ray_sbt_off");
   v->ray_sbt_stride = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_ray_sbt_stride");
   v->ray_miss_idx   = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_ray_miss_idx");
   v->ray_origin     = nir_variable_create(s, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rt_ray_origin");
   v->ray_tmin       = nir_variable_create(s, nir_var_shader_temp, glsl_float_type(), "rt_ray_tmin");
   v->ray_dir        = nir_variable_create(s, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rt_ray_dir");
   v->ray_tmax       = nir_variable_create(s, nir_var_shader_temp, glsl_float_type(), "rt_ray_tmax");

   v->hit_t          = nir_variable_create(s, nir_var_shader_temp, glsl_float_type(), "rt_hit_t");
   v->hit_kind       = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_hit_kind");
   v->prim_id        = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_prim_id");
   v->geom_idx       = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_geom_idx");
   v->inst_custom_idx = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_inst_custom_idx");
   v->inst_id        = nir_variable_create(s, nir_var_shader_temp, glsl_uint_type(), "rt_inst_id");
   v->obj_origin     = nir_variable_create(s, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rt_obj_origin");
   v->obj_dir        = nir_variable_create(s, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rt_obj_dir");
   for (unsigned c = 0; c < 3; c++) {
      v->otw_col[c] = nir_variable_create(s, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rt_otw_col");
      v->wto_col[c] = nir_variable_create(s, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rt_wto_col");
      v->tri_vtx[c] = nir_variable_create(s, nir_var_shader_temp, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rt_tri_vtx");
   }
}

static void
nvk_rt_push_call_link(nir_builder *b, const struct nvk_rt_cps_vars *v,
                      nir_def *link_off_from_caller, uint32_t resume_id)
{
   nir_def *sp = nir_load_var(b, v->stack_ptr);
   nir_def *pp = nir_load_var(b, v->payload_ptr);
   nir_def *pd = nir_load_var(b, v->packed_depth);
   nir_def *link_addr = nir_iadd(b, sp, link_off_from_caller);
   nir_def *packed = nir_vec4(b, nir_imm_int(b, resume_id), sp, pp, pd);
   nir_store_scratch(b, packed, link_addr, .write_mask = 0xf, .align_mul = 16);
}

static void
nvk_rt_pop_call_link(nir_builder *b, const struct nvk_rt_cps_vars *v)
{
   nir_def *sp = nir_load_var(b, v->stack_ptr);
   nir_def *link_addr = nir_iadd_imm(b, sp, -(int32_t)NVK_RT_CALL_LINK_SIZE);
   nir_def *packed = nir_load_scratch(b, 4, 32, link_addr, .align_mul = 16);
   nir_store_var(b, v->next_id, nir_channel(b, packed, 0), 1);
   nir_store_var(b, v->stack_ptr, nir_channel(b, packed, 1), 1);
   nir_store_var(b, v->payload_ptr, nir_channel(b, packed, 2), 1);
   nir_store_var(b, v->packed_depth, nir_channel(b, packed, 3), 1);
}

/* Lower a stage-local variable's references using explicit per-stage sizing so
 * pipeline libraries report accurate per-stage stack sizes. */
static uint32_t
nvk_rt_estimate_stage_stack(const nir_shader *orig_nir)
{
   uint32_t out_bytes = 0;
   nir_foreach_variable_with_modes(var, orig_nir, nir_var_shader_call_data_out) {
      unsigned sz = 0, var_align = 0;
      glsl_get_natural_size_align_bytes(var->type, &sz, &var_align);
      if (var_align < 4) var_align = 4;
      out_bytes = align(out_bytes, var_align) + sz;
   }
   if (orig_nir->info.stage == MESA_SHADER_CLOSEST_HIT &&
       nvk_rt_shader_has_var_mode(orig_nir, nir_var_ray_hit_attrib) &&
       nvk_rt_shader_has_calls(orig_nir)) {
      out_bytes = ALIGN_POT(out_bytes + NVK_RT_HIT_ATTRIB_SIZE, 16);
   }
   uint32_t est = ALIGN_POT(orig_nir->scratch_size + out_bytes, 16);
   if (nvk_rt_shader_has_calls(orig_nir))
      est += NVK_RT_CALL_LINK_SIZE;
   return est;
}

/* Inline context for AnyHit / Intersection (which stay inside the single
 * shared BVH traversal handler). */
struct nvk_rt_traversal_stage_ctx {
   const struct nvk_rt_pipeline *pipeline;
   const struct nvk_rt_cps_vars *cps;
   nir_shader *dst_nir;

   nir_variable *rq_var;
   bool is_isect;
   nir_def *launch_id;
   nir_def *launch_size;
   nir_def *shader_record_ptr;
   nir_def *orig_origin;
   nir_def *orig_dir;
   nir_def *orig_tmin;
   nir_def *orig_tmax;
   nir_def *orig_flags;
   nir_def *orig_cull_mask;
   nir_def *hit_kind_val;
   nir_def *candidate_hit_t;

   nir_variable *ahit_result_var;
   nir_def *isect_ahit_id;
   nir_def *isect_hit_rec_ptr;
   nir_variable *comm_hit_kind_var;
};

static void
nvk_rt_inline_trav_stage(nir_builder *b, const struct nvk_rt_stage *stage,
                         const struct nvk_rt_traversal_stage_ctx *ctx);

static bool
nvk_rt_lower_trav_sysvals_instr(nir_builder *b, nir_intrinsic_instr *intr,
                                void *data)
{
   const struct nvk_rt_traversal_stage_ctx *ctx = data;
   nir_def *val = NULL;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_scratch_base_ptr: {
      unsigned tag = nir_intrinsic_base(intr);
      if (tag == NVK_RT_BASE_PAYLOAD_PTR)
         val = nir_load_var(b, ctx->cps->payload_ptr);
      else if (tag == NVK_RT_BASE_STACK_PTR)
         val = nir_load_var(b, ctx->cps->stack_ptr);
      else if (tag == NVK_RT_BASE_CAND_ATTRIB)
         val = nir_imm_int(b, NVK_RT_SCRATCH_CAND_ATTRIB_OFF);
      else
         return false;
      break;
   }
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
      if (ctx->candidate_hit_t != NULL) {
         val = ctx->candidate_hit_t;
      } else {
         val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                           .ray_query_value = nir_ray_query_value_intersection_t,
                           .committed = ctx->is_isect);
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
                        .committed = false);
      break;
   case nir_intrinsic_load_ray_object_direction:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_object_ray_direction,
                        .committed = false);
      break;
   case nir_intrinsic_load_ray_object_to_world:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_object_to_world,
                        .committed = false,
                        .column = nir_intrinsic_column(intr));
      break;
   case nir_intrinsic_load_ray_world_to_object:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_world_to_object,
                        .committed = false,
                        .column = nir_intrinsic_column(intr));
      break;
   case nir_intrinsic_load_ray_geometry_index:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_geometry_index,
                        .committed = false);
      break;
   case nir_intrinsic_load_ray_instance_custom_index:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_instance_custom_index,
                        .committed = false);
      break;
   case nir_intrinsic_load_primitive_id:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_primitive_index,
                        .committed = false);
      break;
   case nir_intrinsic_load_instance_id:
      val = nir_rq_load(b, 1, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_instance_id,
                        .committed = false);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      val = ctx->hit_kind_val ? ctx->hit_kind_val : nir_imm_int(b, 0xFE);
      break;
   case nir_intrinsic_load_ray_triangle_vertex_positions:
      val = nir_rq_load(b, 3, 32, &nir_build_deref_var(b, ctx->rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
                        .committed = false,
                        .column = nir_intrinsic_column(intr));
      break;
   default:
      return false;
   }

   nir_def_rewrite_uses(&intr->def, val);
   nir_instr_remove(&intr->instr);
   return true;
}

static void
nvk_rt_emit_trav_stage_switch(nir_builder *b,
                              const struct nvk_rt_pipeline *pipeline,
                              mesa_shader_stage kind, nir_def *stage_id_def,
                              const struct nvk_rt_traversal_stage_ctx *base_ctx)
{
   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      const struct nvk_rt_stage *st = &pipeline->stages[i];
      if (st->stage != kind)
         continue;
      nir_push_if(b, nir_ieq_imm(b, stage_id_def, st->stage_id));
      nvk_rt_inline_trav_stage(b, st, base_ctx);
      nir_pop_if(b, NULL);
   }
}

static void
nvk_rt_lower_report_intersection(nir_builder *b, nir_intrinsic_instr *intr,
                                 const struct nvk_rt_traversal_stage_ctx *ictx)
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
            struct nvk_rt_traversal_stage_ctx actx = *ictx;
            actx.is_isect = false;
            actx.shader_record_ptr = ictx->isect_hit_rec_ptr;
            actx.hit_kind_val = hit_kind;
            actx.candidate_hit_t = hit_t;
            nvk_rt_emit_trav_stage_switch(b, ictx->pipeline, MESA_SHADER_ANY_HIT,
                                          ictx->isect_ahit_id, &actx);
         }
         nir_pop_if(b, NULL);

         nir_def *ares = nir_load_var(b, ictx->ahit_result_var);
         nir_push_if(b, nir_ine_imm(b, ares, 1));
         {
            nir_rq_generate_intersection(b, &nir_build_deref_var(b, ictx->rq_var)->def,
                                         hit_t);
            nvk_rt_copy_scratch_fixed(b, NVK_RT_SCRATCH_COMM_ATTRIB_OFF,
                                      NVK_RT_SCRATCH_CAND_ATTRIB_OFF,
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
         nvk_rt_copy_scratch_fixed(b, NVK_RT_SCRATCH_COMM_ATTRIB_OFF,
                                   NVK_RT_SCRATCH_CAND_ATTRIB_OFF,
                                   NVK_RT_HIT_ATTRIB_SIZE);
         nir_store_var(b, ictx->comm_hit_kind_var, hit_kind, 1);
         nir_store_var(b, accepted_var, nir_imm_true(b), 1);
      }
   }
   nir_pop_if(b, NULL);

   nir_def_rewrite_uses(&intr->def, nir_load_var(b, accepted_var));
}

static void
nvk_rt_inline_trav_stage(nir_builder *b, const struct nvk_rt_stage *stage,
                         const struct nvk_rt_traversal_stage_ctx *ctx)
{
   nir_shader *s = nir_shader_clone(NULL, stage->nir);
   nir_function_impl *s_impl = nir_shader_get_entrypoint(s);

   /* Preserve any pre-existing stage scratch before lowering RT variables */
   if (s->scratch_size > 0)
      nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_STACK_PTR);

   /* rayPayloadInEXT accesses dynamic payload_ptr + off */
   if (nir_lower_vars_to_explicit_types(s, nir_var_shader_call_data_in,
                                        glsl_get_natural_size_align_bytes)) {
      nir_foreach_variable_with_modes(var, s, nir_var_shader_call_data_in)
         var->data.driver_location = 0;
      nir_lower_explicit_io(s, nir_var_shader_call_data_in,
                            nir_address_format_32bit_offset);
      nir_remove_dead_variables(s, nir_var_shader_call_data_in, NULL);
      nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_PAYLOAD_PTR);
   }

   /* hitAttributeEXT uses fixed candidate slot [0..32) */
   if (nir_lower_vars_to_explicit_types(s, nir_var_ray_hit_attrib,
                                        glsl_get_natural_size_align_bytes)) {
      nir_foreach_variable_with_modes(var, s, nir_var_ray_hit_attrib) {
         var->data.mode = nir_var_shader_call_data_in;
         var->data.driver_location = 0;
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
      nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_CAND_ATTRIB);
   }

   /* Lower AnyHit ignore_ray_intersection / terminate_ray -> return */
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
               break;
            }
         }
      }
      if (had_ahit_term) {
         nir_progress(true, s_impl, nir_metadata_none);
         NIR_PASS(_, s, nir_lower_returns);
      }
   }

   /* Snapshot existing report_ray_intersection before inlining */
   struct set *existing_reports = _mesa_pointer_set_create(NULL);
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_report_ray_intersection) {
            _mesa_set_add(existing_reports, instr);
         }
      }
   }

   nir_inline_function_impl(b, nir_shader_get_entrypoint(s), NULL, var_remap);
   _mesa_hash_table_destroy(var_remap, NULL);
   ralloc_free(s);

   nir_intrinsic_instr *cursor_anchor = nir_nop(b);
   /* Lower stage-local sysvals AFTER inlining and freeing `s` so no nir_src
    * inside temporary `s` ever links into outer `b->shader` def->uses lists.
    * Run before lowering new_reports so Intersection sysvals resolve with
    * `ictx` before nested AnyHit stages are inlined with `actx`. */
   nir_shader_intrinsics_pass(ctx->dst_nir, nvk_rt_lower_trav_sysvals_instr,
                              nir_metadata_control_flow, (void *)ctx);

   struct util_dynarray new_reports = UTIL_DYNARRAY_INIT;
   nir_foreach_block(block, b->impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic ==
                nir_intrinsic_report_ray_intersection &&
             !_mesa_set_search(existing_reports, instr)) {
            util_dynarray_append(&new_reports, instr);
         }
      }
   }
   _mesa_set_destroy(existing_reports, NULL);

   util_dynarray_foreach(&new_reports, nir_instr *, ip) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(*ip);
      nir_builder rb = nir_builder_at(nir_before_instr(&intr->instr));
      nvk_rt_lower_report_intersection(&rb, intr, ctx);
      nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&new_reports);
   b->cursor = nir_instr_remove(&cursor_anchor->instr);
}

/* Emit the single shared BVH traversal state (NVK_RT_SHADER_ID_TRAVERSAL). */
static void
nvk_rt_emit_traversal_state(nir_builder *b,
                            const struct nvk_rt_pipeline *pipeline,
                            const struct nvk_rt_cps_vars *cps,
                            nir_def *launch_id, nir_def *launch_size)
{
   nir_def *accel      = nir_load_var(b, cps->ray_accel);
   nir_def *ray_flags  = nir_load_var(b, cps->ray_flags);
   nir_def *cull_mask  = nir_load_var(b, cps->ray_cull_mask);
   nir_def *sbt_offset = nir_load_var(b, cps->ray_sbt_offset);
   nir_def *sbt_stride = nir_load_var(b, cps->ray_sbt_stride);
   nir_def *miss_index = nir_load_var(b, cps->ray_miss_idx);
   nir_def *origin     = nir_load_var(b, cps->ray_origin);
   nir_def *tmin       = nir_load_var(b, cps->ray_tmin);
   nir_def *dir        = nir_load_var(b, cps->ray_dir);
   nir_def *tmax       = nir_load_var(b, cps->ray_tmax);

   nir_variable *rq_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rt_rq");
   rq_var->data.ray_query = true;

   nir_variable *comm_hit_kind_var =
      nir_local_variable_create(b->impl, glsl_uint_type(), "rt_comm_hit_kind");
   nir_store_var(b, comm_hit_kind_var, nir_imm_int(b, 0xFE), 1);

   bool has_ahit  = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_ANY_HIT);
   bool has_isect = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_INTERSECTION);
   bool has_chit  = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_CLOSEST_HIT);
   bool has_miss  = nvk_rt_has_stage_kind(pipeline, MESA_SHADER_MISS);

   nir_variable *ahit_result_var = NULL;
   if (has_ahit || has_isect) {
      ahit_result_var =
         nir_variable_create(b->shader, nir_var_shader_temp, glsl_uint_type(),
                             "rt_ahit_res");
   }

   nir_def *hit_addr = nvk_rt_load_root(
      b, 1, 64, nvk_root_descriptor_offset(rt.hit_addr));
   nir_def *hit_stride = nvk_rt_load_root(
      b, 1, 32, nvk_root_descriptor_offset(rt.hit_stride));
   nir_def *miss_addr = nvk_rt_load_root(
      b, 1, 64, nvk_root_descriptor_offset(rt.miss_addr));
   nir_def *miss_stride = nvk_rt_load_root(
      b, 1, 32, nvk_root_descriptor_offset(rt.miss_stride));

   nir_def *rq_flags = ray_flags;
   if (!has_isect) {
      uint32_t forced_rq_flags = SpvRayFlagsSkipAABBsKHRMask |
                                 (!has_ahit ? NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES : 0u);
      rq_flags = nir_ior_imm(b, ray_flags, forced_rq_flags);
   }

   {
      nir_intrinsic_instr *rq_init =
         nir_intrinsic_instr_create(b->shader, nir_intrinsic_rq_initialize);
      rq_init->src[0] = nir_src_for_ssa(&nir_build_deref_var(b, rq_var)->def);
      rq_init->src[1] = nir_src_for_ssa(accel);
      rq_init->src[2] = nir_src_for_ssa(rq_flags);
      rq_init->src[3] = nir_src_for_ssa(cull_mask);
      rq_init->src[4] = nir_src_for_ssa(origin);
      rq_init->src[5] = nir_src_for_ssa(tmin);
      rq_init->src[6] = nir_src_for_ssa(dir);
      rq_init->src[7] = nir_src_for_ssa(tmax);
      nir_builder_instr_insert(b, &rq_init->instr);
   }

   nir_push_loop(b);
   {
      nir_def *proceed = nir_rq_proceed(b, 1, &nir_build_deref_var(b, rq_var)->def);
      nir_push_if(b, nir_inot(b, proceed));
      {
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);

      if (!has_ahit && !has_isect) {
         /* Opaque/auto-confirm triangle-only pipeline: ttu_only handles all hits
          * inside nir_rq_proceed with zero candidate loads and zero traversal SLM. */
      } else if (has_ahit && !has_isect) {
         /* Triangle-only AnyHit pipeline: no procedural AABB candidates exist. */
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

         nir_push_if(b, nir_ine_imm(b, hit_addr, 0));
         {
            nir_def *ahit_id = nir_load_global(
               b, 1, 32, nir_iadd_imm(b, hit_rec_addr,
                  offsetof(struct nvk_rt_group_handle, any_hit)),
               .align_mul = 4);

            nir_push_if(b, nir_ine_imm(b, ahit_id, 0));
            {
               nir_def *bary = nir_rq_load(
                  b, 2, 32, &nir_build_deref_var(b, rq_var)->def,
                  .ray_query_value = nir_ray_query_value_intersection_barycentrics,
                  .committed = false);
               nir_store_scratch(b, bary, nir_imm_int(b, NVK_RT_SCRATCH_CAND_ATTRIB_OFF),
                                 .write_mask = 0x3, .align_mul = 4);

               nir_def *front = nir_rq_load(
                  b, 1, 1, &nir_build_deref_var(b, rq_var)->def,
                  .ray_query_value = nir_ray_query_value_intersection_front_face,
                  .committed = false);
               nir_def *tri_hit_kind = nir_bcsel(b, front,
                                                 nir_imm_int(b, 0xFE),
                                                 nir_imm_int(b, 0xFF));

               nir_store_var(b, ahit_result_var, nir_imm_int(b, 0), 1);

               struct nvk_rt_traversal_stage_ctx actx = {
                  .pipeline = pipeline,
                  .cps = cps,
                  .dst_nir = b->shader,
                  .rq_var = rq_var,
                  .is_isect = false,
                  .launch_id = launch_id,
                  .launch_size = launch_size,
                  .shader_record_ptr = hit_rec_ptr,
                  .orig_origin = origin,
                  .orig_dir = dir,
                  .orig_tmin = tmin,
                  .orig_tmax = tmax,
                  .orig_flags = ray_flags,
                  .orig_cull_mask = cull_mask,
                  .hit_kind_val = tri_hit_kind,
                  .ahit_result_var = ahit_result_var,
               };
               nvk_rt_emit_trav_stage_switch(b, pipeline, MESA_SHADER_ANY_HIT,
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
                     nir_def *bary = nir_rq_load(
                        b, 2, 32, &nir_build_deref_var(b, rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_barycentrics,
                        .committed = false);
                     nir_store_scratch(b, bary, nir_imm_int(b, NVK_RT_SCRATCH_CAND_ATTRIB_OFF),
                                       .write_mask = 0x3, .align_mul = 4);

                     nir_def *front = nir_rq_load(
                        b, 1, 1, &nir_build_deref_var(b, rq_var)->def,
                        .ray_query_value = nir_ray_query_value_intersection_front_face,
                        .committed = false);
                     nir_def *tri_hit_kind = nir_bcsel(b, front,
                                                       nir_imm_int(b, 0xFE),
                                                       nir_imm_int(b, 0xFF));

                     nir_store_var(b, ahit_result_var, nir_imm_int(b, 0), 1);

                     struct nvk_rt_traversal_stage_ctx actx = {
                        .pipeline = pipeline,
                        .cps = cps,
                        .dst_nir = b->shader,
                        .rq_var = rq_var,
                        .is_isect = false,
                        .launch_id = launch_id,
                        .launch_size = launch_size,
                        .shader_record_ptr = hit_rec_ptr,
                        .orig_origin = origin,
                        .orig_dir = dir,
                        .orig_tmin = tmin,
                        .orig_tmax = tmax,
                        .orig_flags = ray_flags,
                        .orig_cull_mask = cull_mask,
                        .hit_kind_val = tri_hit_kind,
                        .ahit_result_var = ahit_result_var,
                     };
                     nvk_rt_emit_trav_stage_switch(b, pipeline, MESA_SHADER_ANY_HIT,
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
                     struct nvk_rt_traversal_stage_ctx ictx = {
                        .pipeline = pipeline,
                        .cps = cps,
                        .dst_nir = b->shader,
                        .rq_var = rq_var,
                        .is_isect = true,
                        .launch_id = launch_id,
                        .launch_size = launch_size,
                        .shader_record_ptr = hit_rec_ptr,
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
                        .comm_hit_kind_var = comm_hit_kind_var,
                     };
                     nvk_rt_emit_trav_stage_switch(b, pipeline, MESA_SHADER_INTERSECTION,
                                                   isect_id, &ictx);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_pop_if(b, NULL);
            }
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_loop(b, NULL);

   /* Post-traversal: dispatch to MISS, CLOSEST_HIT, or immediately pop return frame */
   nir_def *comm_type = nir_rq_load(
      b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
      .ray_query_value = nir_ray_query_value_intersection_type,
      .committed = true);

   nir_variable *dispatched_var =
      nir_local_variable_create(b->impl, glsl_bool_type(), "rt_trav_dispatched");
   nir_store_var(b, dispatched_var, nir_imm_false(b), 1);

   nir_push_if(b, nir_ieq_imm(b, comm_type, 0));
   {
      if (has_miss) {
         nir_push_if(b, nir_ine_imm(b, miss_addr, 0));
         {
            nir_def *miss_rec_addr = nir_iadd(
               b, miss_addr,
               nir_imul(b, nir_u2u64(b, miss_index), nir_u2u64(b, miss_stride)));
            nir_def *miss_id = nir_load_global(b, 1, 32, miss_rec_addr, .align_mul = 4);
            nir_def *miss_rec_ptr = nir_iadd_imm(b, miss_rec_addr, NVK_RT_HANDLE_SIZE);

            nir_push_if(b, nir_ine_imm(b, miss_id, 0));
            {
               nir_store_var(b, cps->next_id, miss_id, 1);
               nir_store_var(b, cps->shader_rec_ptr, miss_rec_ptr, 1);
               nir_store_var(b, cps->hit_t, tmax, 1);
               nir_store_var(b, cps->hit_kind, nir_imm_int(b, 0), 1);
               nir_store_var(b, dispatched_var, nir_imm_true(b), 1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_push_else(b, NULL);
   {
      if (has_chit) {
         nir_def *skip_chit = nir_test_mask(b, ray_flags,
                                            SpvRayFlagsSkipClosestHitShaderKHRMask);
         nir_push_if(b, nir_iand(b, nir_inot(b, skip_chit),
                                    nir_ine_imm(b, hit_addr, 0)));
         {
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

            nir_push_if(b, nir_ine_imm(b, chit_id, 0));
            {
               nir_push_if(b, nir_ieq_imm(b, comm_type, 1));
               {
                  nir_def *bary = nir_rq_load(
                     b, 2, 32, &nir_build_deref_var(b, rq_var)->def,
                     .ray_query_value = nir_ray_query_value_intersection_barycentrics,
                     .committed = true);
                  nir_store_scratch(b, bary, nir_imm_int(b, NVK_RT_SCRATCH_COMM_ATTRIB_OFF),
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

               nir_store_var(b, cps->next_id, chit_id, 1);
               nir_store_var(b, cps->shader_rec_ptr, hit_rec_ptr, 1);

               if (cps->needs_hit_t) {
                  nir_store_var(b, cps->hit_t,
                     nir_rq_load(b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
                                 .ray_query_value = nir_ray_query_value_intersection_t,
                                 .committed = true), 1);
               }
               if (cps->needs_hit_kind) {
                  nir_store_var(b, cps->hit_kind,
                                nir_load_var(b, comm_hit_kind_var), 1);
               }
               if (cps->needs_geom_idx)
                  nir_store_var(b, cps->geom_idx, geom_idx, 1);
               if (cps->needs_prim_id) {
                  nir_store_var(b, cps->prim_id,
                     nir_rq_load(b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
                                 .ray_query_value = nir_ray_query_value_intersection_primitive_index,
                                 .committed = true), 1);
               }
               if (cps->needs_inst_id) {
                  nir_store_var(b, cps->inst_id,
                     nir_rq_load(b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
                                 .ray_query_value = nir_ray_query_value_intersection_instance_id,
                                 .committed = true), 1);
               }
               if (cps->needs_inst_custom_idx) {
                  nir_store_var(b, cps->inst_custom_idx,
                     nir_rq_load(b, 1, 32, &nir_build_deref_var(b, rq_var)->def,
                                 .ray_query_value = nir_ray_query_value_intersection_instance_custom_index,
                                 .committed = true), 1);
               }
               if (cps->needs_obj_ray) {
                  nir_store_var(b, cps->obj_origin,
                     nir_rq_load(b, 3, 32, &nir_build_deref_var(b, rq_var)->def,
                                 .ray_query_value = nir_ray_query_value_intersection_object_ray_origin,
                                 .committed = true), 0x7);
                  nir_store_var(b, cps->obj_dir,
                     nir_rq_load(b, 3, 32, &nir_build_deref_var(b, rq_var)->def,
                                 .ray_query_value = nir_ray_query_value_intersection_object_ray_direction,
                                 .committed = true), 0x7);
               }
               if (cps->needs_otw) {
                  for (unsigned c = 0; c < 3; c++) {
                     nir_store_var(b, cps->otw_col[c],
                        nir_rq_load(b, 3, 32, &nir_build_deref_var(b, rq_var)->def,
                                    .ray_query_value = nir_ray_query_value_intersection_object_to_world,
                                    .committed = true, .column = c), 0x7);
                  }
               }
               if (cps->needs_wto) {
                  for (unsigned c = 0; c < 3; c++) {
                     nir_store_var(b, cps->wto_col[c],
                        nir_rq_load(b, 3, 32, &nir_build_deref_var(b, rq_var)->def,
                                    .ray_query_value = nir_ray_query_value_intersection_world_to_object,
                                    .committed = true, .column = c), 0x7);
                  }
               }
               if (cps->needs_tri_vtx) {
                  nir_push_if(b, nir_ieq_imm(b, comm_type, 1));
                  {
                     for (unsigned c = 0; c < 3; c++) {
                        nir_store_var(b, cps->tri_vtx[c],
                           nir_rq_load(b, 3, 32, &nir_build_deref_var(b, rq_var)->def,
                                       .ray_query_value = nir_ray_query_value_intersection_triangle_vertex_positions,
                                       .committed = true, .column = c), 0x7);
                     }
                  }
                  nir_pop_if(b, NULL);
               }
               nir_store_var(b, dispatched_var, nir_imm_true(b), 1);
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
   }
   nir_pop_if(b, NULL);

   nir_push_if(b, nir_inot(b, nir_load_var(b, dispatched_var)));
   {
      nvk_rt_pop_call_link(b, cps);
   }
   nir_pop_if(b, NULL);
}

struct nvk_rt_cps_lower_state {
   const struct nvk_rt_cps_vars *cps;
   const struct nvk_rt_cps_part *part;
   const uint32_t *resume_ids;
   uint32_t num_resumes;
   uint32_t max_ray_depth;
   bool has_traversal;
   bool has_callable;
   nir_def *launch_id;
   nir_def *launch_size;
   nir_variable *did_call_var;
};

static bool
nvk_rt_lower_cps_sysvals_instr(nir_builder *b, nir_intrinsic_instr *intr,
                               void *data)
{
   const struct nvk_rt_cps_lower_state *st = data;
   const struct nvk_rt_cps_vars *v = st->cps;
   nir_def *val = NULL;

   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_scratch_base_ptr: {
      unsigned tag = nir_intrinsic_base(intr);
      if (tag == NVK_RT_BASE_STACK_PTR)
         val = nir_load_var(b, v->stack_ptr);
      else if (tag == NVK_RT_BASE_PAYLOAD_PTR)
         val = nir_load_var(b, v->payload_ptr);
      else if (tag == NVK_RT_BASE_COMM_ATTRIB)
         val = nir_imm_int(b, NVK_RT_SCRATCH_COMM_ATTRIB_OFF);
      else
         return false;
      break;
   }
   case nir_intrinsic_load_ray_launch_id:
      val = st->launch_id;
      break;
   case nir_intrinsic_load_ray_launch_size:
      val = st->launch_size;
      break;
   case nir_intrinsic_load_shader_record_ptr:
      val = nir_load_var(b, v->shader_rec_ptr);
      break;
   case nir_intrinsic_load_ray_world_origin:
      val = nir_load_var(b, v->ray_origin);
      break;
   case nir_intrinsic_load_ray_world_direction:
      val = nir_load_var(b, v->ray_dir);
      break;
   case nir_intrinsic_load_ray_t_min:
      val = nir_load_var(b, v->ray_tmin);
      break;
   case nir_intrinsic_load_ray_t_max:
      val = (st->part->stage == MESA_SHADER_MISS) ?
               nir_load_var(b, v->ray_tmax) : nir_load_var(b, v->hit_t);
      break;
   case nir_intrinsic_load_ray_flags:
      val = nir_load_var(b, v->ray_flags);
      break;
   case nir_intrinsic_load_cull_mask:
      val = nir_iand_imm(b, nir_load_var(b, v->ray_cull_mask), 0xFF);
      break;
   case nir_intrinsic_load_ray_object_origin:
      val = nir_load_var(b, v->obj_origin);
      break;
   case nir_intrinsic_load_ray_object_direction:
      val = nir_load_var(b, v->obj_dir);
      break;
   case nir_intrinsic_load_ray_object_to_world:
      val = nir_load_var(b, v->otw_col[MIN2(nir_intrinsic_column(intr), 2u)]);
      break;
   case nir_intrinsic_load_ray_world_to_object:
      val = nir_load_var(b, v->wto_col[MIN2(nir_intrinsic_column(intr), 2u)]);
      break;
   case nir_intrinsic_load_ray_geometry_index:
      val = nir_load_var(b, v->geom_idx);
      break;
   case nir_intrinsic_load_ray_instance_custom_index:
      val = nir_load_var(b, v->inst_custom_idx);
      break;
   case nir_intrinsic_load_primitive_id:
      val = nir_load_var(b, v->prim_id);
      break;
   case nir_intrinsic_load_instance_id:
      val = nir_load_var(b, v->inst_id);
      break;
   case nir_intrinsic_load_ray_hit_kind:
      val = nir_load_var(b, v->hit_kind);
      break;
   case nir_intrinsic_load_ray_triangle_vertex_positions:
      val = nir_load_var(b, v->tri_vtx[MIN2(nir_intrinsic_column(intr), 2u)]);
      break;
   default:
      return false;
   }

   nir_def_rewrite_uses(&intr->def, val);
   nir_instr_remove(&intr->instr);
   return true;
}

/* Prepare a callable stage (RAYGEN / CLOSEST_HIT / MISS / CALLABLE) using
 * nir_lower_shader_calls() into 1 entry part + num_resumes continuation parts. */
static void
nvk_rt_prepare_callable_stage(void *mem_ctx,
                              struct nvk_rt_stage *stage,
                              struct util_dynarray *parts_out,
                              uint32_t *resume_counter,
                              uint32_t **resume_ids_out,
                              uint32_t *num_resumes_out)
{
   nir_shader *s = nir_shader_clone(mem_ctx, stage->nir);
   nir_function_impl *s_impl = nir_shader_get_entrypoint(s);

   NIR_PASS(_, s, nir_lower_returns);
   s_impl = nir_shader_get_entrypoint(s);

   bool has_calls = nvk_rt_shader_has_calls(s);
   if (has_calls)
      nvk_rt_hoist_entry_sysvals(s);

   /* 1. Preserve any pre-existing stage scratch at the start of the frame */
   uint32_t frame_cursor = ALIGN_POT(s->scratch_size, 16);
   if (frame_cursor > 0)
      nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_STACK_PTR);

   /* 2. Lower rayPayloadInEXT / callableDataInEXT -> dynamic payload_ptr + off */
   s->scratch_size = 0;
   if (nir_lower_vars_to_explicit_types(s, nir_var_shader_call_data_in,
                                        glsl_get_natural_size_align_bytes)) {
      nir_foreach_variable_with_modes(var, s, nir_var_shader_call_data_in)
         var->data.driver_location = 0;
      nir_lower_explicit_io(s, nir_var_shader_call_data_in,
                            nir_address_format_32bit_offset);
      nir_remove_dead_variables(s, nir_var_shader_call_data_in, NULL);
      nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_PAYLOAD_PTR);
   }
   s->scratch_size = frame_cursor;

   /* 3. Lower hitAttributeEXT (ClosestHit). If the stage invokes nested calls,
    * snapshot committed hitAttributeEXT [32..64) into the stage's own frame
    * [hit_frame_off..+32) so nested hits cannot clobber reads after resume. */
   if (nir_lower_vars_to_explicit_types(s, nir_var_ray_hit_attrib,
                                        glsl_get_natural_size_align_bytes)) {
      const uint32_t hit_frame_off = has_calls ? frame_cursor : 0;
      nir_foreach_variable_with_modes(var, s, nir_var_ray_hit_attrib) {
         var->data.mode = nir_var_shader_call_data_in;
         var->data.driver_location = hit_frame_off;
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

      if (has_calls) {
         nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_STACK_PTR);

         nir_builder sb = nir_builder_at(nir_before_impl(s_impl));
         nir_def *sp = nir_load_scratch_base_ptr(&sb, 1, 32, NVK_RT_BASE_STACK_PTR);
         nir_def *ca = nir_load_scratch_base_ptr(&sb, 1, 32, NVK_RT_BASE_COMM_ATTRIB);
         for (uint32_t off = 0; off < NVK_RT_HIT_ATTRIB_SIZE; off += 4) {
            nir_def *val = nir_load_scratch(&sb, 1, 32, nir_iadd_imm(&sb, ca, off),
                                            .align_mul = 4);
            nir_store_scratch(&sb, val, nir_iadd_imm(&sb, sp, hit_frame_off + off),
                              .write_mask = 1, .align_mul = 4);
         }
         frame_cursor += NVK_RT_HIT_ATTRIB_SIZE;
         s->scratch_size = ALIGN_POT(frame_cursor, 16);
      } else {
         nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_COMM_ATTRIB);
         s->scratch_size = frame_cursor;
      }
   }

   /* 4. Lower outgoing rayPayloadEXT / callableDataEXT into caller frame */
   s->scratch_size = ALIGN_POT(s->scratch_size, 16);
   if (nir_lower_vars_to_explicit_types(s, nir_var_shader_call_data_out,
                                        glsl_get_natural_size_align_bytes)) {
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
      /* All pre-existing, call_data_in, and hit_attrib scratch ops already
       * depend on load_scratch_base_ptr, so only call_data_out is untagged. */
      nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_STACK_PTR);
   }
   s->scratch_size = ALIGN_POT(s->scratch_size, 16);
   const uint32_t frame_base_size = s->scratch_size;

   /* 5. Split calls using nir_lower_shader_calls() into CPS parts */
   nir_shader **resume_shaders = NULL;
   uint32_t num_resumes = 0;
   uint32_t *resume_ids = NULL;
   uint32_t max_part_scratch = frame_base_size;

   if (has_calls) {
      const nir_lower_shader_calls_options sc_opts = {
         .address_format = nir_address_format_32bit_offset,
         .stack_alignment = 16,
         .localized_loads = true,
      };
      nir_lower_shader_calls(s, &sc_opts, &resume_shaders, &num_resumes, mem_ctx);

      /* All pre-existing scratch ops (payloads, hit_attrib, pre-existing local
       * scratch) reference load_scratch_base_ptr; only newly emitted spill/fill
       * ops from nir_lower_shader_calls are untagged. */
      nvk_rt_rebase_untagged_scratch(s, NVK_RT_BASE_STACK_PTR);
      max_part_scratch = MAX2(max_part_scratch, ALIGN_POT(s->scratch_size, 16));

      if (num_resumes > 0) {
         resume_ids = rzalloc_array(mem_ctx, uint32_t, num_resumes);
         for (uint32_t c = 0; c < num_resumes; c++) {
            resume_ids[c] = NVK_RT_SHADER_ID_RESUME_BIT | (++(*resume_counter));
            nvk_rt_rebase_untagged_scratch(resume_shaders[c], NVK_RT_BASE_STACK_PTR);
            max_part_scratch = MAX2(max_part_scratch,
                                    ALIGN_POT(resume_shaders[c]->scratch_size, 16));
         }
      }
   }

   stage->stack_size = max_part_scratch + (num_resumes > 0 ? NVK_RT_CALL_LINK_SIZE : 0);

   struct nvk_rt_cps_part entry_part = {
      .dispatch_id = stage->stage_id,
      .stage = stage->stage,
      .frame_base_size = frame_base_size,
      .is_resume = false,
      .nir = s,
   };
   util_dynarray_append(parts_out, entry_part);

   for (uint32_t c = 0; c < num_resumes; c++) {
      struct nvk_rt_cps_part rpart = {
         .dispatch_id = resume_ids[c],
         .stage = stage->stage,
         .frame_base_size = frame_base_size,
         .is_resume = true,
         .nir = resume_shaders[c],
      };
      util_dynarray_append(parts_out, rpart);
   }

   *resume_ids_out = resume_ids;
   *num_resumes_out = num_resumes;
}

static void
nvk_rt_lower_cps_calls_in_part(nir_shader *part_nir,
                               const struct nvk_rt_cps_part *part,
                               const struct nvk_rt_cps_vars *v,
                               const uint32_t *resume_ids,
                               uint32_t num_resumes,
                               uint32_t max_ray_depth,
                               bool has_traversal,
                               bool has_callable,
                               nir_variable *did_call_var)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(part_nir);
   struct util_dynarray calls = UTIL_DYNARRAY_INIT;
   struct util_dynarray resumes = UTIL_DYNARRAY_INIT;
   struct util_dynarray halts = UTIL_DYNARRAY_INIT;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
            if (op == nir_intrinsic_rt_trace_ray ||
                op == nir_intrinsic_rt_execute_callable)
               util_dynarray_append(&calls, instr);
            else if (op == nir_intrinsic_rt_resume)
               util_dynarray_append(&resumes, instr);
         } else if (instr->type == nir_instr_type_jump &&
                    nir_instr_as_jump(instr)->type == nir_jump_halt) {
            util_dynarray_append(&halts, instr);
         }
      }
   }

   /* Remove rt_resume marker intrinsics */
   util_dynarray_foreach(&resumes, nir_instr *, ip) {
      nir_instr_remove(*ip);
   }
   util_dynarray_fini(&resumes);

   /* Rewrite nir_jump_halt -> nir_jump_return so it exits only this CPS part */
   util_dynarray_foreach(&halts, nir_instr *, ip) {
      nir_instr_as_jump(*ip)->type = nir_jump_return;
   }
   util_dynarray_fini(&halts);

   /* Lower rt_trace_ray and rt_execute_callable to CPS state transitions */
   util_dynarray_foreach(&calls, nir_instr *, ip) {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(*ip);
      nir_builder cb = nir_builder_at(nir_before_instr(&intr->instr));
      uint32_t call_idx = nir_intrinsic_call_idx(intr);
      uint32_t resume_id = (call_idx < num_resumes) ? resume_ids[call_idx] : 0;
      uint32_t link_off = ALIGN_POT(MAX2(nir_intrinsic_stack_size(intr),
                                         part->frame_base_size), 16);
      uint32_t next_sp_off = link_off + NVK_RT_CALL_LINK_SIZE;

      if (did_call_var != NULL)
         nir_store_var(&cb, did_call_var, nir_imm_true(&cb), 1);

      if (intr->intrinsic == nir_intrinsic_rt_trace_ray) {
         if (has_traversal && max_ray_depth > 0) {
            nir_def *cur_depth = nir_iand_imm(&cb, nir_load_var(&cb, v->packed_depth), 0xFFFFu);
            nir_push_if(&cb, nir_ult_imm(&cb, cur_depth, max_ray_depth));
            {
               nvk_rt_push_call_link(&cb, v, nir_imm_int(&cb, link_off), resume_id);

               nir_def *sp = nir_load_var(&cb, v->stack_ptr);
               nir_store_var(&cb, v->payload_ptr, nir_iadd(&cb, sp, intr->src[10].ssa), 1);
               nir_store_var(&cb, v->stack_ptr, nir_iadd_imm(&cb, sp, next_sp_off), 1);
               nir_store_var(&cb, v->packed_depth,
                             nir_iadd_imm(&cb, nir_load_var(&cb, v->packed_depth), 1), 1);

               nir_store_var(&cb, v->ray_accel, intr->src[0].ssa, 1);
               nir_store_var(&cb, v->ray_flags, intr->src[1].ssa, 1);
               nir_store_var(&cb, v->ray_cull_mask, intr->src[2].ssa, 1);
               nir_store_var(&cb, v->ray_sbt_offset, intr->src[3].ssa, 1);
               nir_store_var(&cb, v->ray_sbt_stride, intr->src[4].ssa, 1);
               nir_store_var(&cb, v->ray_miss_idx, intr->src[5].ssa, 1);
               nir_store_var(&cb, v->ray_origin, intr->src[6].ssa, 0x7);
               nir_store_var(&cb, v->ray_tmin, intr->src[7].ssa, 1);
               nir_store_var(&cb, v->ray_dir, intr->src[8].ssa, 0x7);
               nir_store_var(&cb, v->ray_tmax, intr->src[9].ssa, 1);
               nir_store_var(&cb, v->next_id, nir_imm_int(&cb, NVK_RT_SHADER_ID_TRAVERSAL), 1);
            }
            nir_push_else(&cb, NULL);
            {
               nir_store_var(&cb, v->next_id, nir_imm_int(&cb, resume_id), 1);
            }
            nir_pop_if(&cb, NULL);
         } else {
            nir_store_var(&cb, v->next_id, nir_imm_int(&cb, resume_id), 1);
         }
      } else {
         /* rt_execute_callable */
         if (has_callable) {
            nir_def *call_addr = nvk_rt_load_root(
               &cb, 1, 64, nvk_root_descriptor_offset(rt.callable_addr));
            nir_def *call_stride = nvk_rt_load_root(
               &cb, 1, 32, nvk_root_descriptor_offset(rt.callable_stride));
            nir_def *cdepth = nir_ushr_imm(&cb, nir_load_var(&cb, v->packed_depth), 16);
            nir_def *can_call = nir_iand(&cb,
               nir_ult_imm(&cb, cdepth, NVK_RT_MAX_CALLABLE_DEPTH),
               nir_ine_imm(&cb, call_addr, 0));

            nir_store_var(&cb, v->next_id, nir_imm_int(&cb, resume_id), 1);
            nir_push_if(&cb, can_call);
            {
               nir_def *sbt_idx = intr->src[0].ssa;
               nir_def *rec_addr = nir_iadd(&cb, call_addr,
                  nir_imul(&cb, nir_u2u64(&cb, sbt_idx), nir_u2u64(&cb, call_stride)));
               nir_def *call_id = nir_load_global(&cb, 1, 32, rec_addr, .align_mul = 4);
               nir_def *rec_ptr = nir_iadd_imm(&cb, rec_addr, NVK_RT_HANDLE_SIZE);

               nir_push_if(&cb, nir_ine_imm(&cb, call_id, 0));
               {
                  nvk_rt_push_call_link(&cb, v, nir_imm_int(&cb, link_off), resume_id);

                  nir_def *sp = nir_load_var(&cb, v->stack_ptr);
                  nir_store_var(&cb, v->payload_ptr, nir_iadd(&cb, sp, intr->src[1].ssa), 1);
                  nir_store_var(&cb, v->stack_ptr, nir_iadd_imm(&cb, sp, next_sp_off), 1);
                  nir_store_var(&cb, v->packed_depth,
                                nir_iadd_imm(&cb, nir_load_var(&cb, v->packed_depth), 1u << 16), 1);
                  nir_store_var(&cb, v->shader_rec_ptr, rec_ptr, 1);
                  nir_store_var(&cb, v->next_id, call_id, 1);
               }
               nir_pop_if(&cb, NULL);
            }
            nir_pop_if(&cb, NULL);
         } else {
            nir_store_var(&cb, v->next_id, nir_imm_int(&cb, resume_id), 1);
         }
      }
      nir_instr_remove(&intr->instr);
   }
   util_dynarray_fini(&calls);
}

struct nvk_rt_dispatch_entry {
   uint32_t dispatch_id;
   bool is_traversal;
   const struct nvk_rt_cps_part *part;
   const uint32_t *resume_ids;
   uint32_t num_resumes;
};

static int
nvk_rt_cmp_dispatch_entry(const void *a, const void *b)
{
   const struct nvk_rt_dispatch_entry *ea = a;
   const struct nvk_rt_dispatch_entry *eb = b;
   if (ea->dispatch_id < eb->dispatch_id) return -1;
   if (ea->dispatch_id > eb->dispatch_id) return 1;
   return 0;
}

static void
nvk_rt_inline_dispatch_entry(nir_builder *b,
                             const struct nvk_rt_dispatch_entry *e,
                             const struct nvk_rt_pipeline *pipeline,
                             const struct nvk_rt_cps_vars *cps,
                             bool has_traversal, bool has_callable,
                             nir_def *launch_id, nir_def *launch_size)
{
   if (e->is_traversal) {
      nvk_rt_emit_traversal_state(b, pipeline, cps, launch_id, launch_size);
      return;
   }

   const struct nvk_rt_cps_part *part = e->part;
   nir_shader *pnir = nir_shader_clone(NULL, part->nir);
   nir_function_impl *pimpl = nir_shader_get_entrypoint(pnir);

   const bool needs_pop = (part->stage != MESA_SHADER_RAYGEN);
   nir_variable *did_call_var = NULL;
   if (needs_pop) {
      did_call_var = nir_variable_create(pnir, nir_var_shader_temp,
                                         glsl_bool_type(), "rt_did_call");
      nir_builder init_b = nir_builder_at(nir_before_impl(pimpl));
      nir_store_var(&init_b, did_call_var, nir_imm_false(&init_b), 1);
   }

   struct nvk_rt_cps_lower_state lst = {
      .cps = cps,
      .part = part,
      .resume_ids = e->resume_ids,
      .num_resumes = e->num_resumes,
      .max_ray_depth = pipeline->max_recursion_depth,
      .has_traversal = has_traversal,
      .has_callable = has_callable,
      .launch_id = launch_id,
      .launch_size = launch_size,
      .did_call_var = did_call_var,
   };

   struct hash_table *var_remap = _mesa_pointer_hash_table_create(NULL);
   _mesa_hash_table_insert(var_remap, cps->next_id, cps->next_id);
   _mesa_hash_table_insert(var_remap, cps->stack_ptr, cps->stack_ptr);
   _mesa_hash_table_insert(var_remap, cps->payload_ptr, cps->payload_ptr);
   _mesa_hash_table_insert(var_remap, cps->packed_depth, cps->packed_depth);
   _mesa_hash_table_insert(var_remap, cps->shader_rec_ptr, cps->shader_rec_ptr);
   _mesa_hash_table_insert(var_remap, cps->ray_accel, cps->ray_accel);
   _mesa_hash_table_insert(var_remap, cps->ray_flags, cps->ray_flags);
   _mesa_hash_table_insert(var_remap, cps->ray_cull_mask, cps->ray_cull_mask);
   _mesa_hash_table_insert(var_remap, cps->ray_sbt_offset, cps->ray_sbt_offset);
   _mesa_hash_table_insert(var_remap, cps->ray_sbt_stride, cps->ray_sbt_stride);
   _mesa_hash_table_insert(var_remap, cps->ray_miss_idx, cps->ray_miss_idx);
   _mesa_hash_table_insert(var_remap, cps->ray_origin, cps->ray_origin);
   _mesa_hash_table_insert(var_remap, cps->ray_tmin, cps->ray_tmin);
   _mesa_hash_table_insert(var_remap, cps->ray_dir, cps->ray_dir);
   _mesa_hash_table_insert(var_remap, cps->ray_tmax, cps->ray_tmax);
   _mesa_hash_table_insert(var_remap, cps->hit_t, cps->hit_t);
   _mesa_hash_table_insert(var_remap, cps->hit_kind, cps->hit_kind);
   _mesa_hash_table_insert(var_remap, cps->prim_id, cps->prim_id);
   _mesa_hash_table_insert(var_remap, cps->geom_idx, cps->geom_idx);
   _mesa_hash_table_insert(var_remap, cps->inst_custom_idx, cps->inst_custom_idx);
   _mesa_hash_table_insert(var_remap, cps->inst_id, cps->inst_id);
   _mesa_hash_table_insert(var_remap, cps->obj_origin, cps->obj_origin);
   _mesa_hash_table_insert(var_remap, cps->obj_dir, cps->obj_dir);
   for (unsigned c = 0; c < 3; c++) {
      _mesa_hash_table_insert(var_remap, cps->otw_col[c], cps->otw_col[c]);
      _mesa_hash_table_insert(var_remap, cps->wto_col[c], cps->wto_col[c]);
      _mesa_hash_table_insert(var_remap, cps->tri_vtx[c], cps->tri_vtx[c]);
   }

   /* Lower CPS call transitions while keeping part-local vars separate from
    * the outer state variables. Sysvals are lowered post-inlining below so no
    * nir_src in temporary `pnir` links into outer `b->shader` def->uses. */
   nvk_rt_lower_cps_calls_in_part(pnir, part, cps, e->resume_ids, e->num_resumes,
                                  pipeline->max_recursion_depth,
                                  has_traversal, has_callable, did_call_var);
   NIR_PASS(_, pnir, nir_lower_returns);

   if (needs_pop) {
      nir_function_impl *ep = nir_shader_get_entrypoint(pnir);
      nir_block *last = nir_impl_last_block(ep);
      if (!nir_block_ends_in_jump(last)) {
         nir_builder eb = nir_builder_at(nir_after_block(last));
         nir_push_if(&eb, nir_inot(&eb, nir_load_var(&eb, did_call_var)));
         nvk_rt_pop_call_link(&eb, cps);
         nir_pop_if(&eb, NULL);
      }
   }

   /* Re-remap any cps vars referenced inside pnir (they live in b->shader) by
    * cloning pnir's non-cps shader_temp vars into function_temp first. */
   nir_foreach_variable_with_modes(var, pnir, nir_var_shader_temp) {
      if (_mesa_hash_table_search(var_remap, var) == NULL)
         var->data.mode = nir_var_function_temp;
   }
   nir_function_impl *final_impl = nir_shader_get_entrypoint(pnir);
   nir_foreach_block(block, final_impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_deref) {
            nir_deref_instr *d = nir_instr_as_deref(instr);
            if (d->deref_type == nir_deref_type_var &&
                d->var->data.mode == nir_var_function_temp)
               d->modes = nir_var_function_temp;
            else if (d->deref_type != nir_deref_type_var &&
                     nir_deref_instr_parent(d) &&
                     nir_deref_instr_parent(d)->modes == nir_var_function_temp)
               d->modes = nir_var_function_temp;
         }
      }
   }
   nir_foreach_variable_with_modes_safe(var, pnir, nir_var_function_temp) {
      exec_node_remove(&var->node);
      exec_list_push_tail(&final_impl->locals, &var->node);
   }

   nir_inline_function_impl(b, final_impl, NULL, var_remap);
   _mesa_hash_table_destroy(var_remap, NULL);
   ralloc_free(pnir);

   nir_intrinsic_instr *cursor_anchor = nir_nop(b);
   nir_shader_intrinsics_pass(b->shader, nvk_rt_lower_cps_sysvals_instr,
                              nir_metadata_control_flow, &lst);
   b->cursor = nir_instr_remove(&cursor_anchor->instr);
}

/* Balanced binary-search switch tree over sorted dispatch IDs (O(log N) depth). */
static void
nvk_rt_emit_dispatch_tree(nir_builder *b, nir_def *cur_id,
                          const struct nvk_rt_dispatch_entry *entries,
                          uint32_t start, uint32_t end,
                          const struct nvk_rt_pipeline *pipeline,
                          const struct nvk_rt_cps_vars *cps,
                          bool has_traversal, bool has_callable,
                          nir_def *launch_id, nir_def *launch_size)
{
   if (start >= end)
      return;
   if (end - start == 1) {
      nir_push_if(b, nir_ieq_imm(b, cur_id, entries[start].dispatch_id));
      nvk_rt_inline_dispatch_entry(b, &entries[start], pipeline, cps,
                                   has_traversal, has_callable,
                                   launch_id, launch_size);
      nir_pop_if(b, NULL);
      return;
   }

   uint32_t mid = start + (end - start) / 2;
   nir_push_if(b, nir_ult_imm(b, cur_id, entries[mid].dispatch_id));
   nvk_rt_emit_dispatch_tree(b, cur_id, entries, start, mid,
                             pipeline, cps, has_traversal, has_callable,
                             launch_id, launch_size);
   nir_push_else(b, NULL);
   nvk_rt_emit_dispatch_tree(b, cur_id, entries, mid, end,
                             pipeline, cps, has_traversal, has_callable,
                             launch_id, launch_size);
   nir_pop_if(b, NULL);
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
   void *mem_ctx = ralloc_context(NULL);

   struct util_dynarray parts = UTIL_DYNARRAY_INIT;
   uint32_t resume_counter = 0;

   /* Per-stage resume ID table indexed by pipeline stage index */
   uint32_t **stage_resume_ids =
      rzalloc_array(mem_ctx, uint32_t *, MAX2(pipeline->stage_count, 1u));
   uint32_t *stage_num_resumes =
      rzalloc_array(mem_ctx, uint32_t, MAX2(pipeline->stage_count, 1u));

   bool has_callable = false;
   bool has_any_trace_ray = false;

   uint32_t max_rgen_stack = 0;
   uint32_t max_ray_stage_stack = 0;
   uint32_t max_callable_stack = 0;
   uint32_t max_ahit_isect_stack = 0;

   for (uint32_t i = 0; i < pipeline->stage_count; i++) {
      struct nvk_rt_stage *st = &pipeline->stages[i];
      if (st->stage == MESA_SHADER_ANY_HIT ||
          st->stage == MESA_SHADER_INTERSECTION) {
         st->stack_size = ALIGN_POT(st->nir->scratch_size, 16);
         max_ahit_isect_stack = MAX2(max_ahit_isect_stack, st->stack_size);
         continue;
      }

      if (st->stage == MESA_SHADER_CALLABLE)
         has_callable = true;

      uint32_t part_start = util_dynarray_num_elements(&parts, struct nvk_rt_cps_part);
      nvk_rt_prepare_callable_stage(mem_ctx, st, &parts, &resume_counter,
                                    &stage_resume_ids[i], &stage_num_resumes[i]);
      uint32_t part_end = util_dynarray_num_elements(&parts, struct nvk_rt_cps_part);

      for (uint32_t p = part_start; p < part_end; p++) {
         struct nvk_rt_cps_part *cp =
            util_dynarray_element(&parts, struct nvk_rt_cps_part, p);
         nir_foreach_function_impl(impl, cp->nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(instr)->intrinsic ==
                         nir_intrinsic_rt_trace_ray)
                     has_any_trace_ray = true;
               }
            }
         }
      }

      if (st->stage == MESA_SHADER_RAYGEN)
         max_rgen_stack = MAX2(max_rgen_stack, st->stack_size);
      else if (st->stage == MESA_SHADER_CALLABLE)
         max_callable_stack = MAX2(max_callable_stack, st->stack_size);
      else
         max_ray_stage_stack = MAX2(max_ray_stage_stack, st->stack_size);
   }

   /* Build sorted dispatch table */
   struct util_dynarray entries = UTIL_DYNARRAY_INIT;
   const uint32_t num_parts = util_dynarray_num_elements(&parts, struct nvk_rt_cps_part);
   uint32_t cur_stage_idx = 0;
   for (uint32_t p = 0; p < num_parts; p++) {
      const struct nvk_rt_cps_part *cp =
         util_dynarray_element(&parts, struct nvk_rt_cps_part, p);
      if (!cp->is_resume) {
         for (uint32_t i = 0; i < pipeline->stage_count; i++) {
            if (pipeline->stages[i].stage_id == cp->dispatch_id) {
               cur_stage_idx = i;
               break;
            }
         }
      }
      struct nvk_rt_dispatch_entry de = {
         .dispatch_id = cp->dispatch_id,
         .is_traversal = false,
         .part = cp,
         .resume_ids = stage_resume_ids[cur_stage_idx],
         .num_resumes = stage_num_resumes[cur_stage_idx],
      };
      util_dynarray_append(&entries, de);
   }

   if (has_any_trace_ray) {
      struct nvk_rt_dispatch_entry trav = {
         .dispatch_id = NVK_RT_SHADER_ID_TRAVERSAL,
         .is_traversal = true,
      };
      util_dynarray_append(&entries, trav);
   }

   const uint32_t num_entries =
      util_dynarray_num_elements(&entries, struct nvk_rt_dispatch_entry);
   if (num_entries > 1) {
      qsort(util_dynarray_begin(&entries), num_entries,
            sizeof(struct nvk_rt_dispatch_entry), nvk_rt_cmp_dispatch_entry);
   }

   /* Build monolithic compute shader hosting the CPS dispatch loop */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, nak_nir_options(pdev->nak), "nvk_rt_cps");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.use_legacy_math_rules = false;

   struct nvk_rt_cps_vars cps = { 0 };
   nvk_rt_scan_hit_attribs(pipeline, &cps);
   nvk_rt_init_cps_vars(&b, &cps);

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

         nir_store_var(&b, cps.next_id, rgen_id, 1);
         nir_store_var(&b, cps.stack_ptr, nir_imm_int(&b, NVK_RT_SCRATCH_FRAME_BASE), 1);
         nir_store_var(&b, cps.payload_ptr, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, cps.packed_depth, nir_imm_int(&b, 0), 1);
         nir_store_var(&b, cps.shader_rec_ptr, rgen_rec_ptr, 1);

         nir_push_loop(&b);
         {
            nir_def *cur_id = nir_load_var(&b, cps.next_id);
            nir_push_if(&b, nir_ieq_imm(&b, cur_id, NVK_RT_SHADER_ID_END));
            nir_jump(&b, nir_jump_break);
            nir_pop_if(&b, NULL);

            /* Safety net: invalid/corrupt SBT ID exits instead of hanging GPU */
            nir_store_var(&b, cps.next_id, nir_imm_int(&b, NVK_RT_SHADER_ID_END), 1);

            nvk_rt_emit_dispatch_tree(&b, cur_id,
                                      util_dynarray_begin(&entries),
                                      0, num_entries,
                                      pipeline, &cps,
                                      has_any_trace_ray, has_callable,
                                      launch_id, launch_size);
         }
         nir_pop_loop(&b, NULL);
      }
      nir_pop_if(&b, NULL);
   }
   nir_pop_if(&b, NULL);

   util_dynarray_fini(&entries);
   util_dynarray_fini(&parts);
   ralloc_free(mem_ctx);

   /* Size scratch to cover the entire dynamic CPS stack budget BEFORE NAK
    * runs register spilling so NAK spills (>= scratch_size) never collide with
    * live RT continuation frames. */
   const uint32_t total_rt_scratch = ALIGN_POT(
      NVK_RT_SCRATCH_FRAME_BASE +
      max_rgen_stack +
      pipeline->max_recursion_depth * max_ray_stage_stack +
      (has_callable ? NVK_RT_MAX_CALLABLE_DEPTH * max_callable_stack : 0u) +
      max_ahit_isect_stack,
      16);
   b.shader->scratch_size = MAX2(b.shader->scratch_size, total_rt_scratch);

   NIR_PASS(_, b.shader, nir_lower_global_vars_to_local);
   NIR_PASS(_, b.shader, nir_opt_deref);
   NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
   NIR_PASS(_, b.shader, nir_opt_copy_prop);
   nir_index_ssa_defs(b.impl);
   NIR_PASS(_, b.shader, nir_opt_dce);
   nir_validate_shader(b.shader, "after nvk_rt_compile_monolithic CPS");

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

   pipeline->default_stack_size = total_rt_scratch;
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

      NIR_PASS(_, nir, nir_lower_global_vars_to_local);
      NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
      NIR_PASS(_, nir, nir_lower_var_copies);
      NIR_PASS(_, nir, nir_opt_deref);
      NIR_PASS(_, nir, nir_lower_vars_to_ssa);
      if (nir_lower_vars_to_explicit_types(nir, nir_var_function_temp,
                                           glsl_get_natural_size_align_bytes)) {
         /* Dynamically indexed local arrays that cannot become SSA must be
          * lowered into stage scratch before nir_lower_shader_calls so they are
          * rebased onto [stack_ptr + off] and survive across CPS continuations. */
         NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp,
                  nir_address_format_32bit_offset);
         NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
      }
      NIR_PASS(_, nir, nir_lower_tex, &(nir_lower_tex_options){
         .lower_txd_3d = true,
         .lower_txd_cube_map = true,
         .lower_txd_clamp = true,
         .lower_txd_shadow = true,
         .lower_txp = ~0,
         .lower_invalid_implicit_lod = true,
      });
      NIR_PASS(_, nir, nir_normalize_cubemap_coords);
      NIR_PASS(_, nir, nir_lower_image, &(nir_lower_image_options){
         .lower_cube_size = true,
      });
      NIR_PASS(_, nir, nir_lower_system_values);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_constant,
               nir_address_format_64bit_global);
      NIR_PASS(_, nir, nir_opt_copy_prop);
      NIR_PASS(_, nir, nir_opt_dce);

      uint32_t sid = p_atomic_inc_return(&dev->rt_stage_id_alloc);
      own_stage_ids[i] = sid;
      pipeline->stages[pipeline->stage_count++] = (struct nvk_rt_stage) {
         .stage = vk_to_mesa_shader_stage(sinfo->stage),
         .stage_id = sid,
         .stack_size = nvk_rt_estimate_stage_stack(nir),
         .nir = nir,
      };
   }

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

   if (pCreateInfo->pLibraryInfo != NULL) {
      for (uint32_t i = 0; i < pCreateInfo->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(nvk_rt_pipeline, lib,
                        pCreateInfo->pLibraryInfo->pLibraries[i]);
         for (uint32_t s = 0; s < lib->stage_count; s++) {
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
               .stack_size = lib->stages[s].stack_size,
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
   for (unsigned i = 0; i < pipeline->stage_count; i++)
      if (pipeline->stages[i].stage_id == id)
         return pipeline->stages[i].stack_size;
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

#ifdef __APPLE__
   if (rgen_addr) nvkmd_nvgpu_record_bda_va(rgen_addr, 16U);
   if (miss_addr) nvkmd_nvgpu_record_bda_va(miss_addr, 16U);
   if (hit_addr)  nvkmd_nvgpu_record_bda_va(hit_addr, 16U);
   if (call_addr) nvkmd_nvgpu_record_bda_va(call_addr, 16U);
#endif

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

   nvk_cmd_dispatch_rt_indirect(cmd, pipeline->shader, indirectDeviceAddress, false);
}

VKAPI_ATTR void VKAPI_CALL
nvk_CmdTraceRaysIndirect2KHR(
   VkCommandBuffer commandBuffer,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(nvk_cmd_buffer, cmd, commandBuffer);
   struct nvk_rt_pipeline *pipeline = cmd->state.rt.pipeline;

   if (pipeline == NULL || pipeline->shader == NULL)
      return;

   nvk_rt_set_sbt_root(cmd, NULL, NULL, NULL, NULL, 0, 0, 0);
   nvk_cmd_dispatch_rt_indirect(cmd, pipeline->shader, indirectDeviceAddress, true);
}
