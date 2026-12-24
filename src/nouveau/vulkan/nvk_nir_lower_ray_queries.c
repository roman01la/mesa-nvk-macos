/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Complete VK_KHR_ray_query NIR lowering for Mesa NVK (compiles natively
 * to Blackwell sm_120 SASS via Mesa NAK with watertight Woop-Benthin-Wald
 * ray/triangle intersection and full TLAS->BLAS instance traversal).
 */

#include "nvk_shader.h"
#include "nvk_cmd_buffer.h"
#include "nvk_ttu_nir.h"
#include "bvh/nvk_bvh_defines.h"

#include "compiler/nir/nir_builder.h"
#include "compiler/spirv/spirv.h"
#include "util/hash_table.h"

#include <float.h>
#include <stdio.h>
#include <stdlib.h>

static int s_diag_rq = -1;
static inline bool diag_rq_on(void) {
   if (s_diag_rq < 0) {
      const char *v = getenv("NVK_DIAG_COMPUTE");
      s_diag_rq = (v && v[0] == '1') ? 1 : 0;
   }
   return s_diag_rq != 0;
}
static uint32_t g_rq_diag_cnt;

static int s_diag_ttu_rt = -1;
static inline bool diag_ttu_rt_on(void) {
   if (s_diag_ttu_rt < 0) {
      const char *v = getenv("NVK_DIAG_TTU_RUNTIME");
      s_diag_ttu_rt = (v && v[0] == '1') ? 1 : 0;
   }
   return s_diag_ttu_rt != 0;
}

static void
emit_ttu_diag_inc(nir_builder *b, nir_def *diag_addr, uint32_t slot)
{
   if (!diag_addr)
      return;
   nir_def *ballot = nir_ballot(b, 1, 32, nir_imm_true(b));
   nir_def *cnt = nir_u2u64(b, nir_bit_count(b, ballot));
   nir_push_if(b, nir_iand(b, nir_elect(b, 1), nir_ine_imm(b, diag_addr, 0)));
   {
      nir_global_atomic(b, 64,
                        nir_iadd_imm(b, diag_addr, slot * 8u),
                        cnt,
                        .atomic_op = nir_atomic_op_iadd);
   }
   nir_pop_if(b, NULL);
}
#include <math.h>
#include <string.h>

typedef struct {
   nir_variable *variable;
   unsigned array_length;
} rq_variable;

static inline nir_def *
nvk_ray_flag_force_opaque(nir_builder *b, nir_def *flags)
{
   return nir_test_mask(b, flags, SpvRayFlagsOpaqueKHRMask);
}

static inline nir_def *
nvk_ray_flag_force_not_opaque(nir_builder *b, nir_def *flags)
{
   return nir_test_mask(b, flags, SpvRayFlagsNoOpaqueKHRMask);
}

static inline nir_def *
nvk_ray_flag_terminate_on_first_hit(nir_builder *b, nir_def *flags)
{
   return nir_test_mask(b, flags, SpvRayFlagsTerminateOnFirstHitKHRMask);
}

static inline nir_def *
nvk_ray_flag_no_cull_front(nir_builder *b, nir_def *flags)
{
   return nir_ieq_imm(
      b, nir_iand_imm(b, flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask), 0);
}

static inline nir_def *
nvk_ray_flag_no_cull_back(nir_builder *b, nir_def *flags)
{
   return nir_ieq_imm(
      b, nir_iand_imm(b, flags, SpvRayFlagsCullBackFacingTrianglesKHRMask), 0);
}

static inline nir_def *
nvk_ray_flag_no_cull_opaque(nir_builder *b, nir_def *flags)
{
   return nir_ieq_imm(b, nir_iand_imm(b, flags, SpvRayFlagsCullOpaqueKHRMask), 0);
}

static inline nir_def *
nvk_ray_flag_no_cull_no_opaque(nir_builder *b, nir_def *flags)
{
   return nir_ieq_imm(b, nir_iand_imm(b, flags, SpvRayFlagsCullNoOpaqueKHRMask), 0);
}

static inline nir_def *
nvk_ray_flag_no_skip_triangles(nir_builder *b, nir_def *flags)
{
   return nir_ieq_imm(b, nir_iand_imm(b, flags, SpvRayFlagsSkipTrianglesKHRMask), 0);
}

static inline nir_def *
nvk_ray_flag_no_skip_aabbs(nir_builder *b, nir_def *flags)
{
   return nir_ieq_imm(b, nir_iand_imm(b, flags, SpvRayFlagsSkipAABBsKHRMask), 0);
}

struct nvk_leaf_intersection {
   nir_def *node_addr;
   nir_def *primitive_id;
   nir_def *geometry_id_and_flags;
   nir_def *opaque;
};

struct nvk_triangle_intersection {
   struct nvk_leaf_intersection base;
   nir_def *t;
   nir_def *barycentrics;
   nir_def *frontface;
};

struct nvk_ray_traversal_vars {
   nir_deref_instr *tmax;
   nir_deref_instr *origin;
   nir_deref_instr *dir;
   nir_deref_instr *inv_dir;
   nir_deref_instr *bvh_base;
   nir_deref_instr *current_node;
   nir_deref_instr *stack_ptr;
   nir_deref_instr *stack_base;
   nir_deref_instr *stack;
   nir_deref_instr *instance_addr;
   nir_deref_instr *sbt_offset_and_flags;
   nir_deref_instr *ttu_resume_tmin;
   nir_deref_instr *ttu_skips;
};

struct nvk_ray_traversal_args;

typedef void (*nvk_aabb_intersection_cb)(nir_builder *b,
                                         struct nvk_leaf_intersection *intersection,
                                         const struct nvk_ray_traversal_args *args);

typedef void (*nvk_triangle_intersection_cb)(nir_builder *b,
                                             struct nvk_triangle_intersection *intersection,
                                             const struct nvk_ray_traversal_args *args);

struct nvk_ray_traversal_args {
   nir_def *root_bvh_base;
   nir_def *flags;
   nir_def *cull_mask;
   nir_def *origin;
   nir_def *tmin;
   nir_def *dir;

   struct nvk_ray_traversal_vars vars;
   nvk_aabb_intersection_cb aabb_cb;
   nvk_triangle_intersection_cb triangle_cb;
   void *data;
};

static nir_def *
nvk_mul_vec3_mat(nir_builder *b, nir_def *vec, nir_def *matrix[], bool translation)
{
   nir_def *result_components[3] = {
      nir_channel(b, matrix[0], 3),
      nir_channel(b, matrix[1], 3),
      nir_channel(b, matrix[2], 3),
   };
   for (unsigned i = 0; i < 3; ++i) {
      for (unsigned j = 0; j < 3; ++j) {
         nir_def *v =
            nir_fmul(b, nir_channels(b, vec, 1 << j), nir_channels(b, matrix[i], 1 << j));
         result_components[i] = (translation || j) ? nir_fadd(b, result_components[i], v) : v;
      }
   }
   return nir_vec(b, result_components, 3);
}

static nir_def *
nvk_load_node_data(nir_builder *b, nir_def *addr, nir_def **node_data, uint32_t offset)
{
   if (offset < NVK_BVH_NODE_PREFETCH_SIZE && node_data)
      return node_data[offset / 4];

   return nir_load_global(b, 1, 32, nir_iadd_imm(b, addr, offset));
}

static void
nvk_load_wto_matrix(nir_builder *b, nir_def *instance_addr, nir_def **node_data, nir_def **out)
{
   unsigned offset = offsetof(struct nvk_bvh_instance_node, wto_matrix);
   for (unsigned i = 0; i < 3; ++i) {
      if (node_data) {
         out[i] = nir_vec4(b,
            nvk_load_node_data(b, instance_addr, node_data, offset + i * 16 + 0),
            nvk_load_node_data(b, instance_addr, node_data, offset + i * 16 + 4),
            nvk_load_node_data(b, instance_addr, node_data, offset + i * 16 + 8),
            nvk_load_node_data(b, instance_addr, node_data, offset + i * 16 + 12)
         );
      } else {
         out[i] = nir_load_global(b, 4, 32, nir_iadd_imm(b, instance_addr, offset + i * 16));
      }
   }
}

static nir_def *
nvk_load_vertex_position(nir_builder *b, nir_def *primitive_addr, uint32_t index)
{
   return nir_load_global(b, 3, 32, nir_iadd_imm(b, primitive_addr, index * 3 * sizeof(float)));
}

static nir_def *
nvk_build_intersect_ray_box(nir_builder *b, nir_def **node_data, nir_def *ray_tmax,
                            nir_def *origin, nir_def *dir, nir_def *inv_dir)
{
   const struct glsl_type *vec2_type = glsl_vector_type(GLSL_TYPE_FLOAT, 2);
   const struct glsl_type *uvec2_type = glsl_vector_type(GLSL_TYPE_UINT, 2);

   nir_variable *distances =
      nir_local_variable_create(b->impl, vec2_type, "rq_box_dist");
   nir_store_var(b, distances, nir_imm_vec2(b, INFINITY, INFINITY), 0x3);

   nir_variable *child_indices =
      nir_local_variable_create(b->impl, uvec2_type, "rq_box_child");
   nir_store_var(b, child_indices, nir_imm_ivec2(b, NVK_BVH_INVALID_NODE, NVK_BVH_INVALID_NODE), 0x3);

   inv_dir = nir_bcsel(b, nir_feq_imm(b, dir, 0.0f), nir_imm_float(b, FLT_MAX), inv_dir);

   for (int i = 0; i < 2; i++) {
      const uint32_t child_offset = offsetof(struct nvk_bvh_box_node, children[i]);
      const uint32_t coord_offsets[2] = {
         offsetof(struct nvk_bvh_box_node, bounds[i].min.x),
         offsetof(struct nvk_bvh_box_node, bounds[i].max.x),
      };

      nir_def *child_index = nvk_load_node_data(b, NULL, node_data, child_offset);

      nir_def *node_coords[2] = {
         nir_vec3(b,
            nvk_load_node_data(b, NULL, node_data, coord_offsets[0] + 0),
            nvk_load_node_data(b, NULL, node_data, coord_offsets[0] + 4),
            nvk_load_node_data(b, NULL, node_data, coord_offsets[0] + 8)
         ),
         nir_vec3(b,
            nvk_load_node_data(b, NULL, node_data, coord_offsets[1] + 0),
            nvk_load_node_data(b, NULL, node_data, coord_offsets[1] + 4),
            nvk_load_node_data(b, NULL, node_data, coord_offsets[1] + 8)
         ),
      };

      nir_def *min_x = nir_channel(b, node_coords[0], 0);
      nir_def *min_x_is_not_nan = nir_inot(b, nir_fneu(b, min_x, min_x));

      nir_def *bound0 = nir_fmul(b, nir_fsub(b, node_coords[0], origin), inv_dir);
      nir_def *bound1 = nir_fmul(b, nir_fsub(b, node_coords[1], origin), inv_dir);

      nir_def *tmin =
         nir_fmax(b,
                  nir_fmax(b, nir_fmin(b, nir_channel(b, bound0, 0), nir_channel(b, bound1, 0)),
                           nir_fmin(b, nir_channel(b, bound0, 1), nir_channel(b, bound1, 1))),
                  nir_fmin(b, nir_channel(b, bound0, 2), nir_channel(b, bound1, 2)));

      nir_def *tmax =
         nir_fmin(b,
                  nir_fmin(b, nir_fmax(b, nir_channel(b, bound0, 0), nir_channel(b, bound1, 0)),
                           nir_fmax(b, nir_channel(b, bound0, 1), nir_channel(b, bound1, 1))),
                  nir_fmax(b, nir_channel(b, bound0, 2), nir_channel(b, bound1, 2)));

      nir_push_if(b,
                  nir_iand(b, min_x_is_not_nan,
                           nir_iand(b, nir_fge(b, tmax, nir_fmax(b, nir_imm_float(b, 0.0f), tmin)),
                                    nir_flt(b, tmin, ray_tmax))));
      {
         nir_def *new_child_indices[2] = {child_index, child_index};
         nir_store_var(b, child_indices, nir_vec(b, new_child_indices, 2), 1u << i);

         nir_def *new_distances[2] = {tmin, tmin};
         nir_store_var(b, distances, nir_vec(b, new_distances, 2), 1u << i);
      }
      nir_pop_if(b, NULL);
   }

   nir_def *ssa_distances = nir_load_var(b, distances);
   nir_def *ssa_indices = nir_load_var(b, child_indices);
   nir_push_if(b, nir_flt(b, nir_channel(b, ssa_distances, 1), nir_channel(b, ssa_distances, 0)));
   {
      nir_store_var(b, child_indices,
                    nir_vec2(b, nir_channel(b, ssa_indices, 1), nir_channel(b, ssa_indices, 0)),
                    0x3);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, child_indices);
}

static nir_def *
nvk_build_intersect_edge(nir_builder *b, nir_def *v0_x, nir_def *v0_y, nir_def *v1_x, nir_def *v1_y)
{
   nir_def *t_x = nir_fsub(b, v1_x, v0_x);
   nir_def *test_y = nir_feq_imm(b, t_x, 0.0f);
   nir_def *t_y = nir_fsub(b, v1_y, v0_y);
   return nir_bcsel(b, test_y, nir_flt_imm(b, t_y, 0.0f), nir_flt_imm(b, t_x, 0.0f));
}

static nir_def *
nvk_build_intersect_vertex(nir_builder *b, nir_def *v0_x, nir_def *v1_x, nir_def *v2_x)
{
   nir_def *edge0 = nir_fsub(b, v1_x, v0_x);
   nir_def *edge1 = nir_fsub(b, v2_x, v0_x);
   return nir_iand(b, nir_fle_imm(b, edge0, 0.0f), nir_fgt_imm(b, edge1, 0.0f));
}

static nir_def *
nvk_build_intersect_ray_tri(nir_builder *b, nir_def **node_data,
                            nir_def *origin, nir_def *dir)
{
   const struct glsl_type *vec4_type = glsl_vector_type(GLSL_TYPE_FLOAT, 4);

   const uint32_t coord_offsets[3] = {
      offsetof(struct nvk_bvh_triangle_node, coords[0]),
      offsetof(struct nvk_bvh_triangle_node, coords[1]),
      offsetof(struct nvk_bvh_triangle_node, coords[2]),
   };

   nir_def *node_coords[3] = {
      nir_vec3(b,
         nvk_load_node_data(b, NULL, node_data, coord_offsets[0] + 0),
         nvk_load_node_data(b, NULL, node_data, coord_offsets[0] + 4),
         nvk_load_node_data(b, NULL, node_data, coord_offsets[0] + 8)
      ),
      nir_vec3(b,
         nvk_load_node_data(b, NULL, node_data, coord_offsets[1] + 0),
         nvk_load_node_data(b, NULL, node_data, coord_offsets[1] + 4),
         nvk_load_node_data(b, NULL, node_data, coord_offsets[1] + 8)
      ),
      nir_vec3(b,
         nvk_load_node_data(b, NULL, node_data, coord_offsets[2] + 0),
         nvk_load_node_data(b, NULL, node_data, coord_offsets[2] + 4),
         nvk_load_node_data(b, NULL, node_data, coord_offsets[2] + 8)
      ),
   };

   nir_variable *result = nir_local_variable_create(b->impl, vec4_type, "rq_tri_res");
   nir_store_var(b, result, nir_imm_vec4(b, INFINITY, 1.0f, 0.0f, 0.0f), 0xf);

   /* Watertight Ray/Triangle intersection (Woop, Benthin, Wald 2013) */
   nir_def *abs_dir = nir_fabs(b, dir);
   nir_def *abs_dirs[3] = {
      nir_channel(b, abs_dir, 0),
      nir_channel(b, abs_dir, 1),
      nir_channel(b, abs_dir, 2),
   };
   nir_def *kz = nir_bcsel(
      b, nir_fge(b, abs_dirs[0], abs_dirs[1]),
      nir_bcsel(b, nir_fge(b, abs_dirs[0], abs_dirs[2]), nir_imm_int(b, 0), nir_imm_int(b, 2)),
      nir_bcsel(b, nir_fge(b, abs_dirs[1], abs_dirs[2]), nir_imm_int(b, 1), nir_imm_int(b, 2)));
   nir_def *kx = nir_imod_imm(b, nir_iadd_imm(b, kz, 1), 3);
   nir_def *ky = nir_imod_imm(b, nir_iadd_imm(b, kx, 1), 3);
   nir_def *k_indices[3] = {kx, ky, kz};
   nir_def *k = nir_vec(b, k_indices, 3);

   unsigned swap_xy_swizzle[4] = {1, 0, 2, 3};
   k = nir_bcsel(b, nir_flt_imm(b, nir_vector_extract(b, dir, kz), 0.0f),
                 nir_swizzle(b, k, swap_xy_swizzle, 3), k);

   kx = nir_channel(b, k, 0);
   ky = nir_channel(b, k, 1);
   kz = nir_channel(b, k, 2);

   nir_def *sz = nir_frcp(b, nir_vector_extract(b, dir, kz));
   nir_def *sx = nir_fmul(b, nir_vector_extract(b, dir, kx), sz);
   nir_def *sy = nir_fmul(b, nir_vector_extract(b, dir, ky), sz);

   nir_def *v_a = nir_fsub(b, node_coords[0], origin);
   nir_def *v_b = nir_fsub(b, node_coords[1], origin);
   nir_def *v_c = nir_fsub(b, node_coords[2], origin);

   nir_def *ax = nir_fsub(b, nir_vector_extract(b, v_a, kx), nir_fmul(b, sx, nir_vector_extract(b, v_a, kz)));
   nir_def *ay = nir_fsub(b, nir_vector_extract(b, v_a, ky), nir_fmul(b, sy, nir_vector_extract(b, v_a, kz)));
   nir_def *bx = nir_fsub(b, nir_vector_extract(b, v_b, kx), nir_fmul(b, sx, nir_vector_extract(b, v_b, kz)));
   nir_def *by = nir_fsub(b, nir_vector_extract(b, v_b, ky), nir_fmul(b, sy, nir_vector_extract(b, v_b, kz)));
   nir_def *cx = nir_fsub(b, nir_vector_extract(b, v_c, kx), nir_fmul(b, sx, nir_vector_extract(b, v_c, kz)));
   nir_def *cy = nir_fsub(b, nir_vector_extract(b, v_c, ky), nir_fmul(b, sy, nir_vector_extract(b, v_c, kz)));

   nir_def *u = nir_fsub(b, nir_fmul(b, cx, by), nir_fmul(b, cy, bx));
   nir_def *v = nir_fsub(b, nir_fmul(b, ax, cy), nir_fmul(b, ay, cx));
   nir_def *w = nir_fsub(b, nir_fmul(b, bx, ay), nir_fmul(b, by, ax));

   nir_def *cond_back = nir_ior(b, nir_ior(b, nir_flt_imm(b, u, 0.0f), nir_flt_imm(b, v, 0.0f)),
                                    nir_flt_imm(b, w, 0.0f));
   nir_def *cond_front = nir_ior(b, nir_ior(b, nir_fgt_imm(b, u, 0.0f), nir_fgt_imm(b, v, 0.0f)),
                                     nir_fgt_imm(b, w, 0.0f));
   nir_def *cond = nir_inot(b, nir_iand(b, cond_back, cond_front));

   nir_def *is_edge_a = nir_feq_imm(b, u, 0.0f);
   nir_def *is_edge_b = nir_feq_imm(b, v, 0.0f);
   nir_def *is_edge_c = nir_feq_imm(b, w, 0.0f);
   nir_def *cond_edge = nir_ior(b, is_edge_a, nir_ior(b, is_edge_b, is_edge_c));
   nir_def *intersect_edge = cond;
   nir_push_if(b, cond_edge);
   {
      nir_def *ie_a = nir_iand(b, is_edge_a, nvk_build_intersect_edge(b, bx, by, cx, cy));
      nir_def *ie_b = nir_iand(b, is_edge_b, nvk_build_intersect_edge(b, cx, cy, ax, ay));
      nir_def *ie_c = nir_iand(b, is_edge_c, nvk_build_intersect_edge(b, ax, ay, bx, by));
      intersect_edge = nir_iand(b, intersect_edge, nir_ior(b, nir_ior(b, ie_a, ie_b), ie_c));

      nir_def *is_va = nir_iand(b, is_edge_b, is_edge_c);
      nir_def *is_vb = nir_iand(b, is_edge_a, is_edge_c);
      nir_def *is_vc = nir_iand(b, is_edge_a, is_edge_b);
      nir_def *iv_a = nir_iand(b, is_va, nvk_build_intersect_vertex(b, ax, bx, cx));
      nir_def *iv_b = nir_iand(b, is_vb, nvk_build_intersect_vertex(b, bx, cx, ax));
      nir_def *iv_c = nir_iand(b, is_vc, nvk_build_intersect_vertex(b, cx, ax, bx));
      nir_def *is_v = nir_ior(b, nir_ior(b, is_va, is_vb), is_vc);
      nir_def *iv = nir_ior(b, nir_ior(b, iv_a, iv_b), iv_c);
      iv = nir_ior(b, nir_inot(b, is_v), iv);
      intersect_edge = nir_iand(b, intersect_edge, iv);
   }
   nir_pop_if(b, NULL);
   cond = nir_if_phi(b, intersect_edge, cond);

   nir_push_if(b, cond);
   {
      nir_def *det = nir_fadd(b, u, nir_fadd(b, v, w));

      nir_def *az = nir_fmul(b, sz, nir_vector_extract(b, v_a, kz));
      nir_def *bz = nir_fmul(b, sz, nir_vector_extract(b, v_b, kz));
      nir_def *cz = nir_fmul(b, sz, nir_vector_extract(b, v_c, kz));

      nir_def *t =
         nir_fadd(b, nir_fadd(b, nir_fmul(b, u, az), nir_fmul(b, v, bz)), nir_fmul(b, w, cz));
      nir_def *t_signed = nir_fmul(b, nir_fsign(b, det), t);
      nir_def *det_cond_front = nir_inot(b, nir_flt_imm(b, t_signed, 0.0f));

      nir_push_if(b, det_cond_front);
      {
         t = nir_fdiv(b, t, det);
         v = nir_fdiv(b, v, det);
         w = nir_fdiv(b, w, det);

         nir_def *indices[4] = {t, det, v, w};
         nir_store_var(b, result, nir_vec(b, indices, 4), 0xf);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, result);
}

static nir_def *
nvk_build_hit_is_opaque(nir_builder *b, nir_def *sbt_offset_and_flags,
                        nir_def *flags, nir_def *geometry_id_and_flags)
{
   nir_def *opaque = nir_uge_imm(b, nir_ior(b, geometry_id_and_flags, sbt_offset_and_flags),
                                 NVK_INSTANCE_FORCE_OPAQUE | NVK_INSTANCE_NO_FORCE_NOT_OPAQUE);
   opaque = nir_bcsel(b, nvk_ray_flag_force_opaque(b, flags), nir_imm_true(b), opaque);
   opaque = nir_bcsel(b, nvk_ray_flag_force_not_opaque(b, flags), nir_imm_false(b), opaque);
   return opaque;
}

static void
nvk_build_triangle_case(nir_builder *b, const struct nvk_ray_traversal_args *args,
                        nir_def *result, nir_def *node_addr, nir_def **node_data)
{
   if (!args->triangle_cb)
      return;

   struct nvk_triangle_intersection intersection;
   intersection.t = nir_channel(b, result, 0);
   intersection.barycentrics = nir_channels(b, result, 0xc);

   nir_push_if(b, nir_flt(b, intersection.t, nir_load_deref(b, args->vars.tmax)));
   {
      intersection.frontface = nir_fgt_imm(b, nir_channel(b, result, 1), 0.0f);
      nir_def *switch_ccw = nir_test_mask(b, nir_load_deref(b, args->vars.sbt_offset_and_flags),
                                          NVK_INSTANCE_TRIANGLE_FLIP_FACING);
      intersection.frontface = nir_ixor(b, intersection.frontface, switch_ccw);

      nir_def *not_cull = nvk_ray_flag_no_skip_triangles(b, args->flags);
      nir_def *not_facing_cull =
         nir_bcsel(b, intersection.frontface,
                   nvk_ray_flag_no_cull_front(b, args->flags),
                   nvk_ray_flag_no_cull_back(b, args->flags));

      not_cull =
         nir_iand(b, not_cull,
                  nir_ior(b, not_facing_cull,
                          nir_test_mask(b, nir_load_deref(b, args->vars.sbt_offset_and_flags),
                                        NVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE)));

      nir_push_if(b, nir_iand(b, nir_flt(b, args->tmin, intersection.t), not_cull));
      {
         intersection.base.node_addr = node_addr;
         intersection.base.primitive_id =
            nvk_load_node_data(b, node_addr, node_data, offsetof(struct nvk_bvh_triangle_node, primitive_id));
         intersection.base.geometry_id_and_flags =
            nvk_load_node_data(b, node_addr, node_data, offsetof(struct nvk_bvh_triangle_node, geometry_id_and_flags));
         intersection.base.opaque =
            nvk_build_hit_is_opaque(b, nir_load_deref(b, args->vars.sbt_offset_and_flags), args->flags,
                                    intersection.base.geometry_id_and_flags);

         /* Skip triangles marked fully transparent by VK_EXT_opacity_micromap
          * unless FORCE_OPAQUE overrides opacity micromap state. */
         nir_def *omm_transparent =
            nir_test_mask(b, intersection.base.geometry_id_and_flags,
                          NVK_GEOMETRY_OMM_TRANSPARENT);
         nir_def *omm_skip =
            nir_iand(b, omm_transparent, nir_inot(b, nvk_ray_flag_force_opaque(b, args->flags)));

         not_cull = nir_bcsel(b, intersection.base.opaque,
                              nvk_ray_flag_no_cull_opaque(b, args->flags),
                              nvk_ray_flag_no_cull_no_opaque(b, args->flags));
         not_cull = nir_iand(b, not_cull, nir_inot(b, omm_skip));
         nir_push_if(b, not_cull);
         {
            args->triangle_cb(b, &intersection, args);
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);
}

static void
nvk_build_aabb_case(nir_builder *b, const struct nvk_ray_traversal_args *args,
                    nir_def *node_addr, nir_def **node_data)
{
   if (!args->aabb_cb)
      return;

   struct nvk_leaf_intersection intersection;
   intersection.node_addr = node_addr;
   intersection.primitive_id =
      nvk_load_node_data(b, node_addr, node_data, offsetof(struct nvk_bvh_aabb_node, primitive_id));
   intersection.geometry_id_and_flags =
      nvk_load_node_data(b, node_addr, node_data, offsetof(struct nvk_bvh_aabb_node, geometry_id_and_flags));
   intersection.opaque = nvk_build_hit_is_opaque(b, nir_load_deref(b, args->vars.sbt_offset_and_flags),
                                                 args->flags, intersection.geometry_id_and_flags);

   nir_def *not_cull =
      nir_bcsel(b, intersection.opaque,
                nvk_ray_flag_no_cull_opaque(b, args->flags),
                nvk_ray_flag_no_cull_no_opaque(b, args->flags));
   not_cull = nir_iand(b, not_cull, nvk_ray_flag_no_skip_aabbs(b, args->flags));
   nir_push_if(b, not_cull);
   {
      args->aabb_cb(b, &intersection, args);
   }
   nir_pop_if(b, NULL);
}

static void
nvk_build_push_stack(nir_builder *b, const struct nvk_ray_traversal_args *args, nir_def *node)
{
   nir_def *stack_ptr = nir_load_deref(b, args->vars.stack_ptr);
   nir_store_deref(b, nir_build_deref_array(b, args->vars.stack, stack_ptr), node, 0x1);
   nir_store_deref(b, args->vars.stack_ptr, nir_iadd_imm(b, stack_ptr, 1), 0x1);
}

static nir_def *
nvk_build_pop_stack(nir_builder *b, const struct nvk_ray_traversal_args *args)
{
   nir_def *stack_ptr = nir_iadd_imm(b, nir_load_deref(b, args->vars.stack_ptr), -1);
   nir_store_deref(b, args->vars.stack_ptr, stack_ptr, 0x1);
   return nir_load_deref(b, nir_build_deref_array(b, args->vars.stack, stack_ptr));
}

/* For dense opaque scenes traverse the entire TLAS on the TTU. For mixed or
 * large scenes the existing software TLAS can still skip traversal of an
 * eligible BLAS by issuing one object-space TTU query against its wrapper.
 * Both paths consume a whole subtree and resume at the existing stack.
 */
static inline bool
ttu_mixed_enabled(void)
{
   static int s_en = -1;
   if (s_en < 0) {
      const char *v = getenv("NVK_NO_TTU_MIXED");
      s_en = (v && v[0] == '1') ? 0 : 1;
   }
   return s_en != 0;
}

static inline bool
ttu_cont_enabled(void)
{
   static int s_en = -1;
   if (s_en < 0) {
      const char *v = getenv("NVK_NO_TTU_CONT");
      s_en = (v && v[0] == '1') ? 0 : 1;
   }
   return s_en != 0;
}

static void
nvk_try_ttu(nir_builder *b, const struct nvk_ray_traversal_args *args,
            nir_def *base, nir_def *node, nir_def *diag_addr,
            nir_variable *incomplete, nir_variable *ttu_cand_yield,
            nir_variable *eff_tmin)
{
   const bool allow_mixed = ttu_mixed_enabled();
   const bool allow_cont = allow_mixed && ttu_cont_enabled() &&
                           args->vars.ttu_resume_tmin != NULL &&
                           args->vars.ttu_skips != NULL &&
                           ttu_cand_yield != NULL;
   const uint32_t allowed = SpvRayFlagsOpaqueKHRMask |
      (allow_mixed ? (SpvRayFlagsNoOpaqueKHRMask | SpvRayFlagsCullOpaqueKHRMask) : 0u) |
      SpvRayFlagsTerminateOnFirstHitKHRMask | SpvRayFlagsSkipClosestHitShaderKHRMask |
      SpvRayFlagsCullBackFacingTrianglesKHRMask | SpvRayFlagsCullFrontFacingTrianglesKHRMask |
      SpvRayFlagsCullNoOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask;
   nir_variable *ttu_done = nir_local_variable_create(b->impl, glsl_bool_type(), "ttu_done");
   nir_store_var(b, ttu_done, nir_imm_false(b), 0x1);
   nir_def *is_root = nir_ieq_imm(b, node, NVK_BVH_ROOT_NODE);
   nir_def *flags_ok = nir_ieq_imm(b, nir_iand_imm(b, args->flags, ~allowed), 0);
   nir_def *top = nir_ieq(b, base, args->root_bvh_base);
   if (diag_addr) {
      nir_push_if(b, is_root);
      {
         nir_push_if(b, top);
         emit_ttu_diag_inc(b, diag_addr, 0); /* root_tlas */
         nir_push_else(b, NULL);
         emit_ttu_diag_inc(b, diag_addr, 1); /* root_blas */
         nir_pop_if(b, NULL);
         nir_push_if(b, nir_inot(b, flags_ok));
         emit_ttu_diag_inc(b, diag_addr, 2); /* fail_flags */
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_def *eligible = nir_iand(b, is_root, flags_ok);
   if (diag_addr) {
      nir_push_if(b, nir_iand(b, eligible, nir_ieq_imm(b, args->cull_mask, 0)));
      emit_ttu_diag_inc(b, diag_addr, 3); /* fail_mask0 */
      nir_pop_if(b, NULL);
   }
   nir_push_if(b, nir_iand(b, eligible, nir_ieq_imm(b, args->cull_mask, 0)));
   {
      nir_store_var(b, ttu_done, nir_imm_true(b), 0x1);
   }
   nir_pop_if(b, NULL);
   nir_push_if(b, nir_iand(b, eligible, nir_ine_imm(b, args->cull_mask, 0)));
   {
      nir_def *inst_flags = nir_load_deref(b, args->vars.sbt_offset_and_flags);
      nir_def *root = nvk_load_node_data(b, base, NULL, offsetof(struct nvk_bvh_header, ttu_root));
      nir_def *size = nvk_load_node_data(b, base, NULL, offsetof(struct nvk_bvh_header, compacted_size));
      nir_def *valid = nir_ine_imm(b, root, 0);
      nir_def *inv = nvk_load_node_data(b, base, NULL,
                                        offsetof(struct nvk_bvh_header, ttu_invalid));
      nir_def *inv_err = nir_iand_imm(b, inv, ~NVK_TTU_FLAG_FORCE_OPAQUE_ONLY);
      nir_def *needs_fo = nir_test_mask(b, inv, NVK_TTU_FLAG_FORCE_OPAQUE_ONLY);
      valid = nir_iand(b, valid, nir_ieq_imm(b, inv_err, 0));

      nir_def *all_opaque;
      nir_def *outer_ok;
      if (allow_mixed) {
         nir_def *blas_all_opaque = nir_ior(
            b, nir_test_mask(b, inst_flags, NVK_INSTANCE_FORCE_OPAQUE),
            nir_iand(b, nir_test_mask(b, inst_flags, NVK_INSTANCE_NO_FORCE_NOT_OPAQUE),
                     nir_inot(b, needs_fo)));
         all_opaque = nir_bcsel(b, top, nir_inot(b, needs_fo), blas_all_opaque);
         all_opaque = nir_ior(b, all_opaque, nvk_ray_flag_force_opaque(b, args->flags));
         all_opaque = nir_iand(b, all_opaque, nir_inot(b, nvk_ray_flag_force_not_opaque(b, args->flags)));
         all_opaque = nir_iand(b, all_opaque, nvk_ray_flag_no_cull_opaque(b, args->flags));
         outer_ok = valid;
      } else {
         nir_def *opaque = nir_bcsel(b, top, nir_imm_true(b),
            nir_ior(b, nvk_ray_flag_force_opaque(b, args->flags),
                    nir_test_mask(b, inst_flags, NVK_INSTANCE_NO_FORCE_NOT_OPAQUE)));
         valid = nir_iand(b, valid, nir_ior(b, nir_inot(b, needs_fo), nvk_ray_flag_force_opaque(b, args->flags)));
         all_opaque = nir_imm_true(b);
         outer_ok = nir_iand(b, valid, opaque);
      }

      if (diag_addr) {
         nir_push_if(b, nir_inot(b, valid));
         emit_ttu_diag_inc(b, diag_addr, 4); /* fail_valid */
         if (!allow_mixed) {
            nir_push_else(b, NULL);
            nir_push_if(b, nir_inot(b, outer_ok));
            emit_ttu_diag_inc(b, diag_addr, 5); /* fail_opaque */
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, outer_ok);
      {
         emit_ttu_diag_inc(b, diag_addr, 6); /* ttu_invoked */
         nir_def *off = nir_bcsel(b, top, root, nir_iadd_imm(b, size,
            (int)NVK_TTU_WRAPPER_ROOT - (int)NVK_TTU_WRAPPER_SIZE));
         nir_def *ptr = nir_iadd(b, base, nir_u2u64(b, off));
         nir_def *origin = nir_load_deref(b, args->vars.origin);
         nir_def *dir = nir_load_deref(b, args->vars.dir);
         nir_def *tmax = nir_load_deref(b, args->vars.tmax);
         nir_def *cull_back = nir_test_mask(b, args->flags, SpvRayFlagsCullBackFacingTrianglesKHRMask);
         nir_def *cull_front = nir_test_mask(b, args->flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask);
         nir_def *both_cull = nir_iand(b, cull_back, cull_front);
         nir_def *hw_cull_active = nir_iand(b, top, nir_inot(b, both_cull));
         nir_def *face_cull = nir_bcsel(b, hw_cull_active,
                                        nir_iand_imm(b, args->flags, 0x30u),
                                        nir_imm_int(b, 0));
         nir_def *use_term = nir_iand(b, all_opaque,
            nir_iand(b, nvk_ray_flag_terminate_on_first_hit(b, args->flags),
                     nir_ior(b, hw_cull_active,
                             nir_iand(b, nir_inot(b, cull_back), nir_inot(b, cull_front)))));

         nir_variable *ttu_tmin = nir_local_variable_create(b->impl, glsl_uint_type(), "ttu_tmin");
         nir_variable *ttu_skips = nir_local_variable_create(b->impl, glsl_uint_type(), "ttu_skips");
         if (allow_cont) {
            nir_def *res_tmin = nir_bcsel(b, top, nir_load_deref(b, args->vars.ttu_resume_tmin),
                                          nir_imm_int(b, 0));
            nir_def *res_skips = nir_bcsel(b, top, nir_load_deref(b, args->vars.ttu_skips),
                                           nir_imm_int(b, 0));
            nir_def *is_resuming = nir_ine_imm(b, res_tmin, 0);
            nir_def *start_tmin = nir_bcsel(b, is_resuming, res_tmin, args->tmin);
            nir_def *start_skips = nir_bcsel(b, is_resuming, res_skips, nir_imm_int(b, 0));
            nir_store_var(b, ttu_tmin, start_tmin, 0x1);
            nir_store_var(b, ttu_skips, start_skips, 0x1);
         } else {
            nir_store_var(b, ttu_tmin, args->tmin, 0x1);
            nir_store_var(b, ttu_skips, nir_imm_int(b, 0), 0x1);
         }

         nir_loop *inner = nir_push_loop(b);
         {
            nir_loop_add_continue_construct(inner);
            nir_def *cur_tmin = nir_load_var(b, ttu_tmin);
            nir_def *skips = nir_load_var(b, ttu_skips);
            if (allow_cont) {
               /* Fast post-confirm exit: after OpRayQueryConfirmIntersectionKHR
                * shrinks closest.t to hit.t, hit.t + 1 ULP >= tmax exits with 0 TTU traces. */
               nir_push_if(b, nir_fge(b, cur_tmin, tmax));
               {
                  emit_ttu_diag_inc(b, diag_addr, 10); /* ttu_culled_tmax_done */
                  nir_store_var(b, ttu_done, nir_imm_true(b), 0x1);
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);
            }
            const struct nvk_ttu_hit hit = nvk_ttu_trace(
               b, ptr, origin, dir, cur_tmin, tmax, args->cull_mask, use_term, face_cull);
            nir_push_if(b, nir_inot(b, hit.hit));
            {
               emit_ttu_diag_inc(b, diag_addr, 7); /* ttu_miss_done */
               nir_store_var(b, ttu_done, nir_imm_true(b), 0x1);
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);

            /* Bounds-check hardware IDs before deriving any global addresses.
             * If the record or interval cannot be interpreted, replay this
             * subtree using its original software root. */
            nir_def *count = nvk_load_node_data(b, base, NULL, offsetof(struct nvk_bvh_header, instance_count));
            nir_def *ok = nir_ult(b, hit.instance, nir_bcsel(b, top, count, nir_imm_int(b, 1)));
            ok = nir_iand(b, ok, hit.direct);
            ok = nir_iand(b, ok, nir_fge(b, hit.t, cur_tmin));
            ok = nir_iand(b, ok, nir_flt(b, hit.t, tmax));
            nir_push_if(b, nir_inot(b, ok));
            {
               emit_ttu_diag_inc(b, diag_addr, 11); /* ttu_fail_ok_bounds */
               nir_jump(b, nir_jump_break);
            }
            nir_pop_if(b, NULL);

            nir_def *start = nvk_load_node_data(b, base, NULL, offsetof(struct nvk_bvh_header, leaf_nodes_offset));
            nir_def *rel = nir_iadd(b, start, nir_imul_imm(b, hit.instance, sizeof(struct nvk_bvh_instance_node)));
            nir_def *inst = nir_bcsel(b, top, nir_iadd(b, base, nir_u2u64(b, rel)),
                                      nir_load_deref(b, args->vars.instance_addr));
            nir_def *sbt = nvk_load_node_data(b, inst, NULL, offsetof(struct nvk_bvh_instance_node, sbt_offset_and_flags));
            /* On TLAS (top=true), GB205 HW TTU already applies FLIP_FACING (inst_flag 0x08). */
            nir_def *frontface = nir_bcsel(b, top, hit.frontface,
               nir_ixor(b, hit.frontface, nir_test_mask(b, sbt, NVK_INSTANCE_TRIANGLE_FLIP_FACING)));
            nir_def *cull_disabled = nir_test_mask(b, sbt, NVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE);
            nir_def *sw_keep_face = nir_ior(b, cull_disabled,
               nir_bcsel(b, frontface,
                         nvk_ray_flag_no_cull_front(b, args->flags),
                         nvk_ray_flag_no_cull_back(b, args->flags)));
            nir_def *keep_face = nir_iand(b, nir_ior(b, hw_cull_active, sw_keep_face),
                                          nir_flt(b, args->tmin, hit.t));

            nir_push_if(b, keep_face);
            {
               nir_def *blas = nir_load_global(b, 1, 64, inst, .align_mul = 8);
               nir_def *n = nvk_load_node_data(b, blas, NULL, offsetof(struct nvk_bvh_header, ttu_leaf_count));
               nir_push_if(b, nir_uge(b, hit.prim, n));
               {
                  emit_ttu_diag_inc(b, diag_addr, 12); /* ttu_fail_prim_bounds */
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);

               nir_def *leaves = nvk_load_node_data(b, blas, NULL, offsetof(struct nvk_bvh_header, leaf_nodes_offset));
               nir_def *pos = nir_iadd(b, leaves, nir_imul_imm(b, hit.prim, sizeof(struct nvk_bvh_triangle_node)));
               nir_def *tri = nir_iadd(b, blas, nir_u2u64(b, pos));
               nir_def *prim_id = nvk_load_node_data(b, tri, NULL, offsetof(struct nvk_bvh_triangle_node, primitive_id));
               nir_def *geom_flags = nvk_load_node_data(b, tri, NULL, offsetof(struct nvk_bvh_triangle_node, geometry_id_and_flags));

               if (allow_mixed) {
                  nir_def *geom_opaque = nir_iand(b,
                     nir_test_mask(b, geom_flags, NVK_GEOMETRY_OPAQUE),
                     nir_inot(b, nir_test_mask(b, geom_flags, NVK_GEOMETRY_OMM_TRANSPARENT)));
                  nir_def *inst_fo = nir_test_mask(b, sbt, NVK_INSTANCE_FORCE_OPAQUE);
                  nir_def *inst_no_fno = nir_test_mask(b, sbt, NVK_INSTANCE_NO_FORCE_NOT_OPAQUE);
                  nir_def *tri_opaque = nir_ior(b, inst_fo, nir_iand(b, inst_no_fno, geom_opaque));
                  tri_opaque = nir_bcsel(b, nvk_ray_flag_force_opaque(b, args->flags),
                                         nir_imm_true(b), tri_opaque);
                  tri_opaque = nir_bcsel(b, nvk_ray_flag_force_not_opaque(b, args->flags),
                                         nir_imm_false(b), tri_opaque);
                  nir_def *keep_opacity = nir_bcsel(b, tri_opaque,
                                                    nvk_ray_flag_no_cull_opaque(b, args->flags),
                                                    nvk_ray_flag_no_cull_no_opaque(b, args->flags));
                  nir_push_if(b, keep_opacity);
                  {
                     nir_push_if(b, tri_opaque);
                     {
                        nir_store_deref(b, args->vars.instance_addr, inst, 1);
                        nir_store_deref(b, args->vars.sbt_offset_and_flags, sbt, 1);
                        struct nvk_triangle_intersection result = {
                           .base = {
                              .node_addr = tri,
                              .primitive_id = prim_id,
                              .geometry_id_and_flags = geom_flags,
                              .opaque = nir_imm_true(b),
                           },
                           .t = hit.t,
                           .barycentrics = hit.bary,
                           .frontface = frontface,
                        };
                        emit_ttu_diag_inc(b, diag_addr, 8); /* ttu_hit_done */
                        nir_store_var(b, ttu_done, nir_imm_true(b), 0x1);
                        args->triangle_cb(b, &result, args);
                        nir_jump(b, nir_jump_break);
                     }
                     nir_push_else(b, NULL);
                     {
                        if (allow_cont) {
                           nir_def *cand_next_tmin = nir_iadd_imm(b, hit.t, 1);
                           nir_def *cand_next_skips = nir_iadd_imm(b, skips, 1);
                           nir_push_if(b, nir_iand(b, top, nir_ult_imm(b, cand_next_skips, 64)));
                           {
                              nir_store_deref(b, args->vars.instance_addr, inst, 1);
                              nir_store_deref(b, args->vars.sbt_offset_and_flags, sbt, 1);
                              nir_store_deref(b, args->vars.ttu_resume_tmin, cand_next_tmin, 0x1);
                              nir_store_deref(b, args->vars.ttu_skips, cand_next_skips, 0x1);
                              nir_store_deref(b, args->vars.current_node,
                                              nir_imm_int(b, NVK_BVH_ROOT_NODE), 0x1);
                              nir_store_var(b, ttu_cand_yield, nir_imm_true(b), 0x1);
                              struct nvk_triangle_intersection result = {
                                 .base = {
                                    .node_addr = tri,
                                    .primitive_id = prim_id,
                                    .geometry_id_and_flags = geom_flags,
                                    .opaque = nir_imm_false(b),
                                 },
                                 .t = hit.t,
                                 .barycentrics = hit.bary,
                                 .frontface = frontface,
                              };
                              args->triangle_cb(b, &result, args);
                           }
                           nir_pop_if(b, NULL);
                        }
                        /* Fallback to SW BVH when >64 skips, BLAS subtree, or cont disabled. */
                        emit_ttu_diag_inc(b, diag_addr, 5); /* fallback_non_opaque */
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               } else {
                  nir_store_deref(b, args->vars.instance_addr, inst, 1);
                  nir_store_deref(b, args->vars.sbt_offset_and_flags, sbt, 1);
                  struct nvk_triangle_intersection result = {
                     .base = {
                        .node_addr = tri,
                        .primitive_id = prim_id,
                        .geometry_id_and_flags = geom_flags,
                        .opaque = nir_imm_true(b),
                     },
                     .t = hit.t,
                     .barycentrics = hit.bary,
                     .frontface = frontface,
                  };
                  emit_ttu_diag_inc(b, diag_addr, 8); /* ttu_hit_done */
                  nir_store_var(b, ttu_done, nir_imm_true(b), 0x1);
                  args->triangle_cb(b, &result, args);
                  nir_jump(b, nir_jump_break);
               }
            }
            nir_pop_if(b, NULL);

            /* Culled face/opacity or exact hit.t == tmin: advance positive float32 tmin
             * by +1 ULP and retry up to 64 times before software fallback. */
            nir_def *next_tmin = nir_iadd_imm(b, hit.t, 1);
            nir_def *next_skips = nir_iadd_imm(b, skips, 1);
            nir_push_if(b, nir_iand(b, nir_ult_imm(b, next_skips, 64),
                                       nir_flt(b, next_tmin, tmax)));
            {
               emit_ttu_diag_inc(b, diag_addr, 9); /* ttu_culled_retry */
               nir_store_var(b, ttu_tmin, next_tmin, 0x1);
               nir_store_var(b, ttu_skips, next_skips, 0x1);
               nir_jump(b, nir_jump_continue);
            }
            nir_pop_if(b, NULL);

            nir_push_if(b, nir_fge(b, next_tmin, tmax));
            {
               emit_ttu_diag_inc(b, diag_addr, 10); /* ttu_culled_tmax_done */
               nir_store_var(b, ttu_done, nir_imm_true(b), 0x1);
            }
            nir_push_else(b, NULL);
            {
               emit_ttu_diag_inc(b, diag_addr, 13); /* ttu_fail_max_skips */
            }
            nir_pop_if(b, NULL);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_loop(b, inner);

         if (allow_cont && eff_tmin != NULL) {
            /* If falling through to SW BVH after advancing tmin via continuation/skips,
             * clamp eff_tmin to (cur_tmin - 1 ULP) so strict t > eff_tmin skips visited hits. */
            nir_def *fin_tmin = nir_load_var(b, ttu_tmin);
            nir_def *adv = nir_iand(b, top,
               nir_iand(b, nir_inot(b, nir_load_var(b, ttu_done)),
                        nir_iand(b, nir_inot(b, nir_load_var(b, ttu_cand_yield)),
                                 nir_iand(b, nir_ine(b, fin_tmin, args->tmin),
                                          nir_fgt_imm(b, fin_tmin, 0.0f)))));
            nir_store_var(b, eff_tmin,
                          nir_bcsel(b, adv, nir_iadd_imm(b, fin_tmin, -1), args->tmin), 0x1);
         }
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   if (allow_cont) {
      nir_push_if(b, nir_load_var(b, ttu_cand_yield));
      {
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);
   }

   nir_push_if(b, nir_load_var(b, ttu_done));
   {
      nir_push_if(b, nir_iand(b, top, nir_ieq_imm(b, nir_load_deref(b, args->vars.stack_ptr), 0)));
      {
         nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
         nir_jump(b, nir_jump_break);
      }
      nir_pop_if(b, NULL);
      nir_jump(b, nir_jump_continue);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
nvk_load_ttu_diag_addr(nir_builder *b, bool gb205_ttu)
{
   if (!gb205_ttu || !diag_ttu_rt_on())
      return NULL;

   const uint32_t off = nvk_root_descriptor_offset(diag_ttu_addr);
   uint32_t cbuf, base;
   if (b->shader->info.stage == MESA_SHADER_COMPUTE) {
      cbuf = 0;
      base = off;
   } else {
      cbuf = NVK_HW_ROOT_TABLE_FIRST_CB + off / NVK_HW_ROOT_TABLE_SIZE;
      base = off % NVK_HW_ROOT_TABLE_SIZE;
   }
   return nir_ldc_nv(b, 1, 64, nir_imm_int(b, cbuf), nir_imm_int(b, 0),
                     .align_mul = 8, .align_offset = 0, .base = base);
}

static nir_def *
nvk_build_ray_traversal(nir_builder *b, const struct nvk_ray_traversal_args *args,
                        bool gb205_ttu)
{
   nir_variable *incomplete = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_incomplete");
   nir_store_var(b, incomplete, nir_imm_true(b), 0x1);
   nir_variable *inv_dir_ready = NULL;
   nir_variable *ttu_cand_yield = NULL;
   nir_variable *eff_tmin = NULL;
   if (gb205_ttu) {
      inv_dir_ready = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_inv_dir_ready");
      nir_store_var(b, inv_dir_ready, nir_imm_false(b), 0x1);
      ttu_cand_yield = nir_local_variable_create(b->impl, glsl_bool_type(), "rq_ttu_cand_yield");
      nir_store_var(b, ttu_cand_yield, nir_imm_false(b), 0x1);
      eff_tmin = nir_local_variable_create(b->impl, glsl_float_type(), "rq_eff_tmin");
      nir_store_var(b, eff_tmin, args->tmin, 0x1);
   }

   nir_def *diag_addr = nvk_load_ttu_diag_addr(b, gb205_ttu);

   nir_loop *loop = nir_push_loop(b);
   {
      nir_loop_add_continue_construct(loop);

      nir_push_if(b, nir_ieq_imm(b, nir_load_deref(b, args->vars.current_node), NVK_BVH_INVALID_NODE));
      {
         nir_push_if(b, nir_ieq_imm(b, nir_load_deref(b, args->vars.stack_ptr), 0));
         {
            nir_store_var(b, incomplete, nir_imm_false(b), 0x1);
            nir_jump(b, nir_jump_break);
         }
         nir_pop_if(b, NULL);

         nir_push_if(b, nir_ige(b, nir_load_deref(b, args->vars.stack_base),
                                nir_load_deref(b, args->vars.stack_ptr)));
         {
            nir_store_deref(b, args->vars.stack_base, nir_imm_int(b, -1), 1);

            nir_store_deref(b, args->vars.bvh_base, args->root_bvh_base, 1);
            nir_store_deref(b, args->vars.origin, args->origin, 7);
            nir_store_deref(b, args->vars.dir, args->dir, 7);
            nir_store_deref(b, args->vars.inv_dir, nir_frcp(b, args->dir), 7);
            if (inv_dir_ready)
               nir_store_var(b, inv_dir_ready, nir_imm_true(b), 0x1);
         }
         nir_pop_if(b, NULL);

         nir_store_deref(b, args->vars.current_node, nvk_build_pop_stack(b, args), 0x1);
      }
      nir_pop_if(b, NULL);

      nir_def *bvh_node = nir_load_deref(b, args->vars.current_node);
      nir_store_deref(b, args->vars.current_node, nir_imm_int(b, NVK_BVH_INVALID_NODE), 0x1);

      nir_def *base = nir_load_deref(b, args->vars.bvh_base);
      if (gb205_ttu) {
         nvk_try_ttu(b, args, base, bvh_node, diag_addr, incomplete, ttu_cand_yield, eff_tmin);
         nir_push_if(b, nir_inot(b, nir_load_var(b, inv_dir_ready)));
         {
            nir_store_deref(b, args->vars.inv_dir,
                            nir_frcp(b, nir_load_deref(b, args->vars.dir)), 0x7);
            nir_store_var(b, inv_dir_ready, nir_imm_true(b), 0x1);
         }
         nir_pop_if(b, NULL);
      }

      emit_ttu_diag_inc(b, diag_addr, 14); /* sw_bvh_iters */

      nir_def *node_addr = nir_iadd(b, base,
                                    nir_u2u64(b, nir_iand_imm(b, bvh_node, ~3u)));

      nir_def *node_data[NVK_BVH_NODE_PREFETCH_SIZE / 4];
      STATIC_ASSERT(ARRAY_SIZE(node_data) == 14);
      nir_def *nd0 = nir_load_global(b, 4, 32, node_addr, .align_mul = 4);
      nir_def *nd1 = nir_load_global(b, 4, 32, nir_iadd_imm(b, node_addr, 16), .align_mul = 4);
      nir_def *nd2 = nir_load_global(b, 4, 32, nir_iadd_imm(b, node_addr, 32), .align_mul = 4);
      nir_def *nd3 = nir_load_global(b, 2, 32, nir_iadd_imm(b, node_addr, 48), .align_mul = 4);
      for (uint32_t i = 0; i < 4; i++) {
         node_data[i] = nir_channel(b, nd0, i);
         node_data[4 + i] = nir_channel(b, nd1, i);
         node_data[8 + i] = nir_channel(b, nd2, i);
      }
      node_data[12] = nir_channel(b, nd3, 0);
      node_data[13] = nir_channel(b, nd3, 1);

      nir_def *tmax = nir_load_deref(b, args->vars.tmax);

      nir_def *node_type = nir_iand_imm(b, bvh_node, 3);
      nir_push_if(b, nir_uge_imm(b, node_type, nvk_bvh_node_internal));
      {
         nir_push_if(b, nir_uge_imm(b, node_type, nvk_bvh_node_instance));
         {
            nir_push_if(b, nir_ieq_imm(b, node_type, nvk_bvh_node_aabb));
            {
               nvk_build_aabb_case(b, args, node_addr, node_data);
            }
            nir_push_else(b, NULL);
            {
               /* TLAS Instance node: transform ray into BLAS object space */
               nir_store_deref(b, args->vars.instance_addr, node_addr, 1);

               nir_def *wto_matrix[3];
               nvk_load_wto_matrix(b, node_addr, node_data, wto_matrix);

               nir_store_deref(b, args->vars.sbt_offset_and_flags, node_data[3], 1);

               nir_def *instance_and_mask = node_data[2];
               nir_push_if(b, nir_ult(b, nir_iand(b, instance_and_mask, args->cull_mask),
                                      nir_imm_int(b, 1 << 24)));
               {
                  nir_jump(b, nir_jump_continue);
               }
               nir_pop_if(b, NULL);

               nir_def *blas_addr = nir_pack_64_2x32_split(b, node_data[0], node_data[1]);
               nir_push_if(b, nir_ieq_imm(b, blas_addr, 0));
               {
                  nir_jump(b, nir_jump_continue);
               }
               nir_pop_if(b, NULL);

               nir_store_deref(b, args->vars.bvh_base, blas_addr, 1);
               nir_store_deref(b, args->vars.stack_base, nir_load_deref(b, args->vars.stack_ptr), 0x1);
               nir_store_deref(b, args->vars.current_node, nir_imm_int(b, NVK_BVH_ROOT_NODE), 0x1);

               nir_store_deref(b, args->vars.origin,
                               nvk_mul_vec3_mat(b, args->origin, wto_matrix, true), 7);
               nir_store_deref(b, args->vars.dir,
                               nvk_mul_vec3_mat(b, args->dir, wto_matrix, false), 7);
               nir_store_deref(b, args->vars.inv_dir,
                               nir_frcp(b, nir_load_deref(b, args->vars.dir)), 7);
            }
            nir_pop_if(b, NULL);
         }
         nir_push_else(b, NULL);
         {
            nir_def *result = nvk_build_intersect_ray_box(
               b, node_data, tmax,
               nir_load_deref(b, args->vars.origin),
               nir_load_deref(b, args->vars.dir),
               nir_load_deref(b, args->vars.inv_dir));

            nir_store_deref(b, args->vars.current_node, nir_channel(b, result, 0), 0x1);

            nir_push_if(b, nir_ine_imm(b, nir_channel(b, result, 1), NVK_BVH_INVALID_NODE));
            {
               nvk_build_push_stack(b, args, nir_channel(b, result, 1));
            }
            nir_pop_if(b, NULL);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         nir_def *result = nvk_build_intersect_ray_tri(
            b, node_data,
            nir_load_deref(b, args->vars.origin),
            nir_load_deref(b, args->vars.dir));

         struct nvk_ray_traversal_args tri_args = *args;
         if (eff_tmin != NULL)
            tri_args.tmin = nir_load_var(b, eff_tmin);
         nvk_build_triangle_case(b, &tri_args, result, node_addr, node_data);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_loop(b, loop);

   return nir_load_var(b, incomplete);
}

/* =========================================================================
 * Ray Query State & Intrinsic Lowering
 * ========================================================================= */

static rq_variable *
rq_variable_create(void *ctx, nir_shader *shader, unsigned array_length,
                   const struct glsl_type *type, const char *name)
{
   rq_variable *result = ralloc(ctx, rq_variable);
   result->array_length = array_length;

   const struct glsl_type *variable_type = type;
   if (array_length != 1)
      variable_type = glsl_array_type(type, array_length, glsl_get_explicit_stride(type));

   result->variable = nir_variable_create(shader, nir_var_shader_temp, variable_type, name);
   return result;
}

static nir_deref_instr *
rq_deref_var(nir_builder *b, nir_def *index, rq_variable *var)
{
   if (var->array_length == 1)
      return nir_build_deref_var(b, var->variable);
   return nir_build_deref_array(b, nir_build_deref_var(b, var->variable), index);
}

static nir_def *
rq_load_var(nir_builder *b, nir_def *index, rq_variable *var)
{
   if (var->array_length == 1)
      return nir_load_var(b, var->variable);
   return nir_load_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, var->variable), index));
}

static void
rq_store_var(nir_builder *b, nir_def *index, rq_variable *var, nir_def *value, unsigned writemask)
{
   if (var->array_length == 1)
      nir_store_var(b, var->variable, value, writemask);
   else
      nir_store_deref(b, nir_build_deref_array(b, nir_build_deref_var(b, var->variable), index),
                      value, writemask);
}

static void
rq_copy_var(nir_builder *b, nir_def *index, rq_variable *dst, rq_variable *src, unsigned mask)
{
   rq_store_var(b, index, dst, rq_load_var(b, index, src), mask);
}

struct ray_query_traversal_vars {
   rq_variable *origin;
   rq_variable *direction;
   rq_variable *bvh_base;
   rq_variable *current_node;
   rq_variable *stack_base;
   rq_variable *stack_ptr;
   rq_variable *stack;
   rq_variable *ttu_resume_tmin;
   rq_variable *ttu_skips;
};

struct ray_query_intersection_vars {
   rq_variable *primitive_addr;
   rq_variable *primitive_id;
   rq_variable *geometry_id_and_flags;
   rq_variable *instance_addr;
   rq_variable *intersection_type;
   rq_variable *opaque;
   rq_variable *frontface;
   rq_variable *sbt_offset_and_flags;
   rq_variable *barycentrics;
   rq_variable *t;
};

#define NVK_TTU_ONLY_MAX_SKIPS 256u

struct ray_query_vars {
   bool ttu_only;
   bool ttu_cand_only;
   bool ttu_single_shot;

   rq_variable *root_bvh_base;
   rq_variable *flags;
   rq_variable *cull_mask;
   rq_variable *origin;
   rq_variable *tmin;
   rq_variable *direction;
   rq_variable *incomplete;

   struct ray_query_intersection_vars closest;
   struct ray_query_intersection_vars candidate;
   struct ray_query_traversal_vars trav;
};

#define VAR_NAME(name) \
   strcat(strcpy(ralloc_size(ctx, strlen(base_name) + strlen(name) + 1), base_name), name)

static struct ray_query_traversal_vars
init_ray_query_traversal_vars(void *ctx, nir_shader *shader, unsigned array_length,
                              const char *base_name)
{
   struct ray_query_traversal_vars result;
   const struct glsl_type *vec3_type = glsl_vector_type(GLSL_TYPE_FLOAT, 3);

   result.origin = rq_variable_create(ctx, shader, array_length, vec3_type, VAR_NAME("_origin"));
   result.direction = rq_variable_create(ctx, shader, array_length, vec3_type, VAR_NAME("_direction"));
   result.bvh_base = rq_variable_create(ctx, shader, array_length, glsl_uint64_t_type(), VAR_NAME("_bvh_base"));
   result.current_node = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_current_node"));
   result.stack_base = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_stack_base"));
   result.stack_ptr = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_stack_ptr"));
   result.stack = rq_variable_create(ctx, shader, array_length,
                                     glsl_array_type(glsl_uint_type(), NVK_MAX_TLAS_DEPTH + NVK_MAX_BLAS_DEPTH, 0),
                                     VAR_NAME("_stack"));
   result.ttu_resume_tmin = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_ttu_resume_tmin"));
   result.ttu_skips = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_ttu_skips"));
   return result;
}

static struct ray_query_intersection_vars
init_ray_query_intersection_vars(void *ctx, nir_shader *shader, unsigned array_length,
                                 const char *base_name)
{
   struct ray_query_intersection_vars result;
   const struct glsl_type *vec2_type = glsl_vector_type(GLSL_TYPE_FLOAT, 2);

   result.primitive_addr = rq_variable_create(ctx, shader, array_length, glsl_uint64_t_type(), VAR_NAME("_primitive_addr"));
   result.primitive_id = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_primitive_id"));
   result.geometry_id_and_flags = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_geometry_id_and_flags"));
   result.instance_addr = rq_variable_create(ctx, shader, array_length, glsl_uint64_t_type(), VAR_NAME("_instance_addr"));
   result.intersection_type = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_intersection_type"));
   result.opaque = rq_variable_create(ctx, shader, array_length, glsl_bool_type(), VAR_NAME("_opaque"));
   result.frontface = rq_variable_create(ctx, shader, array_length, glsl_bool_type(), VAR_NAME("_frontface"));
   result.sbt_offset_and_flags = rq_variable_create(ctx, shader, array_length, glsl_uint_type(), VAR_NAME("_sbt_offset_and_flags"));
   result.barycentrics = rq_variable_create(ctx, shader, array_length, vec2_type, VAR_NAME("_barycentrics"));
   result.t = rq_variable_create(ctx, shader, array_length, glsl_float_type(), VAR_NAME("_t"));
   return result;
}

static void
init_ray_query_vars(nir_shader *shader, unsigned array_length, struct ray_query_vars *dst,
                    const char *base_name, bool ttu_only, bool ttu_cand_only,
                    bool ttu_single_shot)
{
   void *ctx = dst;
   const struct glsl_type *vec3_type = glsl_vector_type(GLSL_TYPE_FLOAT, 3);

   dst->ttu_only = ttu_only;
   dst->ttu_cand_only = ttu_cand_only;
   dst->ttu_single_shot = ttu_single_shot;
   dst->root_bvh_base = rq_variable_create(dst, shader, array_length, glsl_uint64_t_type(), VAR_NAME("_root_bvh_base"));
   dst->flags = rq_variable_create(dst, shader, array_length, glsl_uint_type(), VAR_NAME("_flags"));
   dst->cull_mask = rq_variable_create(dst, shader, array_length, glsl_uint_type(), VAR_NAME("_cull_mask"));
   dst->origin = rq_variable_create(dst, shader, array_length, vec3_type, VAR_NAME("_origin"));
   dst->tmin = rq_variable_create(dst, shader, array_length, glsl_float_type(), VAR_NAME("_tmin"));
   dst->direction = rq_variable_create(dst, shader, array_length, vec3_type, VAR_NAME("_direction"));
   dst->incomplete = rq_variable_create(dst, shader, array_length, glsl_bool_type(), VAR_NAME("_incomplete"));

   dst->closest = init_ray_query_intersection_vars(dst, shader, array_length, VAR_NAME("_closest"));
   if (ttu_only) {
      memset(&dst->candidate, 0, sizeof(dst->candidate));
      memset(&dst->trav, 0, sizeof(dst->trav));
   } else if (ttu_cand_only) {
      dst->candidate = init_ray_query_intersection_vars(dst, shader, array_length, VAR_NAME("_candidate"));
      memset(&dst->trav, 0, sizeof(dst->trav));
      dst->trav.ttu_resume_tmin =
         rq_variable_create(dst, shader, array_length, glsl_uint_type(),
                            VAR_NAME("_top_ttu_resume_tmin"));
      dst->trav.ttu_skips =
         rq_variable_create(dst, shader, array_length, glsl_uint_type(),
                            VAR_NAME("_top_ttu_skips"));
   } else {
      dst->candidate = init_ray_query_intersection_vars(dst, shader, array_length, VAR_NAME("_candidate"));
      dst->trav = init_ray_query_traversal_vars(dst, shader, array_length, VAR_NAME("_top"));
   }
}

#undef VAR_NAME

static void
lower_ray_query_var(nir_shader *shader, nir_variable *ray_query,
                    struct hash_table *ht, bool ttu_only, bool ttu_cand_only,
                    bool ttu_single_shot)
{
   struct ray_query_vars *vars = ralloc(ht, struct ray_query_vars);
   unsigned array_length = 1;
   if (glsl_type_is_array(ray_query->type))
      array_length = glsl_get_length(ray_query->type);

   init_ray_query_vars(shader, array_length, vars,
                       ray_query->name == NULL ? "" : ray_query->name,
                       ttu_only, ttu_cand_only, ttu_single_shot);
   _mesa_hash_table_insert(ht, ray_query, vars);
}

static void
copy_candidate_to_closest(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   rq_copy_var(b, index, vars->closest.primitive_addr, vars->candidate.primitive_addr, 0x1);
   rq_copy_var(b, index, vars->closest.barycentrics, vars->candidate.barycentrics, 0x3);
   rq_copy_var(b, index, vars->closest.geometry_id_and_flags, vars->candidate.geometry_id_and_flags, 0x1);
   rq_copy_var(b, index, vars->closest.instance_addr, vars->candidate.instance_addr, 0x1);
   rq_copy_var(b, index, vars->closest.intersection_type, vars->candidate.intersection_type, 0x1);
   rq_copy_var(b, index, vars->closest.opaque, vars->candidate.opaque, 0x1);
   rq_copy_var(b, index, vars->closest.frontface, vars->candidate.frontface, 0x1);
   rq_copy_var(b, index, vars->closest.sbt_offset_and_flags, vars->candidate.sbt_offset_and_flags, 0x1);
   rq_copy_var(b, index, vars->closest.primitive_id, vars->candidate.primitive_id, 0x1);
   rq_copy_var(b, index, vars->closest.t, vars->candidate.t, 0x1);
}

static void
insert_terminate_on_first_hit(nir_builder *b, nir_def *index, struct ray_query_vars *vars,
                              bool break_on_terminate)
{
   nir_def *terminate_on_first_hit =
      nir_test_mask(b, rq_load_var(b, index, vars->flags), SpvRayFlagsTerminateOnFirstHitKHRMask);
   nir_push_if(b, terminate_on_first_hit);
   {
      rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
      if (break_on_terminate)
         nir_jump(b, nir_jump_break);
   }
   nir_pop_if(b, NULL);
}

enum rq_intersection_type {
   intersection_type_none,
   intersection_type_triangle,
   intersection_type_aabb
};

static void
lower_rq_confirm_intersection(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   if (vars->ttu_only)
      return; /* unreachable when OpaqueKHR | SkipAABBsKHR */
   copy_candidate_to_closest(b, index, vars);
   insert_terminate_on_first_hit(b, index, vars, false);
}

static void
lower_rq_generate_intersection(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
                               struct ray_query_vars *vars)
{
   if (vars->ttu_only)
      return; /* unreachable when OpaqueKHR | SkipAABBsKHR */
   nir_push_if(b, nir_iand(b, nir_fge(b, rq_load_var(b, index, vars->closest.t), instr->src[1].ssa),
                           nir_fge(b, instr->src[1].ssa, rq_load_var(b, index, vars->tmin))));
   {
      copy_candidate_to_closest(b, index, vars);
      insert_terminate_on_first_hit(b, index, vars, false);
      rq_store_var(b, index, vars->closest.t, instr->src[1].ssa, 0x1);
   }
   nir_pop_if(b, NULL);
}

static void
lower_rq_initialize(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
                    struct ray_query_vars *vars)
{
   rq_store_var(b, index, vars->flags, instr->src[2].ssa, 0x1);
   rq_store_var(b, index, vars->cull_mask, nir_ishl_imm(b, instr->src[3].ssa, 24), 0x1);

   rq_store_var(b, index, vars->origin, instr->src[4].ssa, 0x7);
   rq_store_var(b, index, vars->tmin, instr->src[5].ssa, 0x1);
   rq_store_var(b, index, vars->direction, instr->src[6].ssa, 0x7);

   rq_store_var(b, index, vars->closest.t, instr->src[7].ssa, 0x1);
   rq_store_var(b, index, vars->closest.intersection_type, nir_imm_int(b, intersection_type_none), 0x1);

   nir_def *accel_struct = instr->src[1].ssa;

   rq_store_var(b, index, vars->root_bvh_base, accel_struct, 0x1);
   if (vars->ttu_cand_only) {
      rq_store_var(b, index, vars->trav.ttu_resume_tmin, nir_imm_int(b, 0), 0x1);
      rq_store_var(b, index, vars->trav.ttu_skips, nir_imm_int(b, 0), 0x1);
   } else if (!vars->ttu_only) {
      rq_store_var(b, index, vars->trav.origin, instr->src[4].ssa, 0x7);
      rq_store_var(b, index, vars->trav.direction, instr->src[6].ssa, 0x7);
      rq_store_var(b, index, vars->trav.bvh_base, accel_struct, 0x1);
      rq_store_var(b, index, vars->trav.current_node, nir_imm_int(b, NVK_BVH_ROOT_NODE), 0x1);
      rq_store_var(b, index, vars->trav.stack_ptr, nir_imm_int(b, 0), 0x1);
      rq_store_var(b, index, vars->trav.stack_base, nir_imm_int(b, -1), 0x1);
      rq_store_var(b, index, vars->trav.ttu_resume_tmin, nir_imm_int(b, 0), 0x1);
      rq_store_var(b, index, vars->trav.ttu_skips, nir_imm_int(b, 0), 0x1);
   }

   rq_store_var(b, index, vars->incomplete, nir_ine_imm(b, accel_struct, 0), 0x1);
}

static nir_def *
lower_rq_load(nir_builder *b, nir_def *index, nir_intrinsic_instr *instr,
              struct ray_query_vars *vars)
{
   bool committed = nir_intrinsic_committed(instr);
   if (vars->ttu_only && !committed)
      return nir_imm_zero(b, instr->def.num_components, instr->def.bit_size);
   struct ray_query_intersection_vars *intersection = committed ? &vars->closest : &vars->candidate;
   uint32_t column = nir_intrinsic_column(instr);

   nir_ray_query_value value = nir_intrinsic_ray_query_value(instr);
   switch (value) {
   case nir_ray_query_value_flags:
      return nir_iand_imm(b, rq_load_var(b, index, vars->flags),
                          ~NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES);
   case nir_ray_query_value_intersection_barycentrics:
      return rq_load_var(b, index, intersection->barycentrics);
   case nir_ray_query_value_intersection_candidate_aabb_opaque:
      return nir_iand(b, rq_load_var(b, index, vars->candidate.opaque),
                      nir_ieq_imm(b, rq_load_var(b, index, vars->candidate.intersection_type),
                                  intersection_type_aabb));
   case nir_ray_query_value_intersection_front_face:
      return rq_load_var(b, index, intersection->frontface);
   case nir_ray_query_value_intersection_geometry_index:
      return nir_iand_imm(b, rq_load_var(b, index, intersection->geometry_id_and_flags), 0xFFFFFF);
   case nir_ray_query_value_intersection_instance_custom_index: {
      nir_def *instance_node_addr = rq_load_var(b, index, intersection->instance_addr);
      return nir_iand_imm(b,
                          nir_load_global(b, 1, 32,
                                          nir_iadd_imm(b, instance_node_addr,
                                                       offsetof(struct nvk_bvh_instance_node,
                                                                custom_instance_and_mask))),
                          0xFFFFFF);
   }
   case nir_ray_query_value_intersection_instance_id: {
      nir_def *instance_node_addr = rq_load_var(b, index, intersection->instance_addr);
      return nir_load_global(
         b, 1, 32,
         nir_iadd_imm(b, instance_node_addr, offsetof(struct nvk_bvh_instance_node, instance_id)));
   }
   case nir_ray_query_value_intersection_instance_sbt_index:
      return nir_iand_imm(b, rq_load_var(b, index, intersection->sbt_offset_and_flags), 0xFFFFFF);
   case nir_ray_query_value_intersection_object_ray_direction: {
      nir_def *instance_node_addr = rq_load_var(b, index, intersection->instance_addr);
      nir_def *wto_matrix[3];
      nvk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      return nvk_mul_vec3_mat(b, rq_load_var(b, index, vars->direction), wto_matrix, false);
   }
   case nir_ray_query_value_intersection_object_ray_origin: {
      nir_def *instance_node_addr = rq_load_var(b, index, intersection->instance_addr);
      nir_def *wto_matrix[3];
      nvk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      return nvk_mul_vec3_mat(b, rq_load_var(b, index, vars->origin), wto_matrix, true);
   }
   case nir_ray_query_value_intersection_object_to_world: {
      nir_def *instance_node_addr = rq_load_var(b, index, intersection->instance_addr);
      nir_def *rows[3];
      for (unsigned r = 0; r < 3; ++r)
         rows[r] = nir_load_global(
            b, 4, 32,
            nir_iadd_imm(b, instance_node_addr,
                         offsetof(struct nvk_bvh_instance_node, otw_matrix) + r * 16));
      return nir_vec3(b, nir_channel(b, rows[0], column), nir_channel(b, rows[1], column),
                      nir_channel(b, rows[2], column));
   }
   case nir_ray_query_value_intersection_primitive_index:
      return rq_load_var(b, index, intersection->primitive_id);
   case nir_ray_query_value_intersection_t:
      return rq_load_var(b, index, intersection->t);
   case nir_ray_query_value_intersection_type: {
      nir_def *intersection_type = rq_load_var(b, index, intersection->intersection_type);
      if (!committed)
         intersection_type = nir_iadd_imm(b, intersection_type, -1);
      return intersection_type;
   }
   case nir_ray_query_value_intersection_world_to_object: {
      nir_def *instance_node_addr = rq_load_var(b, index, intersection->instance_addr);
      nir_def *wto_matrix[3];
      nvk_load_wto_matrix(b, instance_node_addr, NULL, wto_matrix);
      nir_def *vals[3];
      for (unsigned i = 0; i < 3; ++i)
         vals[i] = nir_channel(b, wto_matrix[i], column);
      return nir_vec(b, vals, 3);
   }
   case nir_ray_query_value_tmin:
      return rq_load_var(b, index, vars->tmin);
   case nir_ray_query_value_world_ray_direction:
      return rq_load_var(b, index, vars->direction);
   case nir_ray_query_value_world_ray_origin:
      return rq_load_var(b, index, vars->origin);
   case nir_ray_query_value_intersection_triangle_vertex_positions:
      return nvk_load_vertex_position(b, rq_load_var(b, index, intersection->primitive_addr), column);
   default:
      UNREACHABLE("Invalid nir_ray_query_value!");
   }
}

struct traversal_data {
   struct ray_query_vars *vars;
   nir_def *index;
};

static void
handle_candidate_aabb(nir_builder *b, struct nvk_leaf_intersection *intersection,
                      const struct nvk_ray_traversal_args *args)
{
   struct traversal_data *data = args->data;
   struct ray_query_vars *vars = data->vars;
   nir_def *index = data->index;

   rq_store_var(b, index, vars->candidate.primitive_id, intersection->primitive_id, 1);
   rq_store_var(b, index, vars->candidate.geometry_id_and_flags,
                intersection->geometry_id_and_flags, 1);
   rq_store_var(b, index, vars->candidate.opaque, intersection->opaque, 0x1);
   rq_store_var(b, index, vars->candidate.intersection_type,
                nir_imm_int(b, intersection_type_aabb), 0x1);

   nir_jump(b, nir_jump_break);
}

static void
handle_candidate_triangle(nir_builder *b, struct nvk_triangle_intersection *intersection,
                          const struct nvk_ray_traversal_args *args)
{
   struct traversal_data *data = args->data;
   struct ray_query_vars *vars = data->vars;
   nir_def *index = data->index;

   rq_store_var(b, index, vars->candidate.barycentrics, intersection->barycentrics, 3);
   rq_store_var(b, index, vars->candidate.primitive_addr, intersection->base.node_addr, 1);
   rq_store_var(b, index, vars->candidate.primitive_id, intersection->base.primitive_id, 1);
   rq_store_var(b, index, vars->candidate.geometry_id_and_flags,
                intersection->base.geometry_id_and_flags, 1);
   rq_store_var(b, index, vars->candidate.t, intersection->t, 0x1);
   rq_store_var(b, index, vars->candidate.opaque, intersection->base.opaque, 0x1);
   rq_store_var(b, index, vars->candidate.frontface, intersection->frontface, 0x1);
   rq_store_var(b, index, vars->candidate.intersection_type,
                nir_imm_int(b, intersection_type_triangle), 0x1);

   nir_push_if(b, intersection->base.opaque);
   {
      copy_candidate_to_closest(b, index, vars);
      insert_terminate_on_first_hit(b, index, vars, true);
   }
   nir_push_else(b, NULL);
   {
      nir_jump(b, nir_jump_break);
   }
   nir_pop_if(b, NULL);
}

static nir_def *
lower_rq_proceed_ttu_only(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   nir_def *diag_addr = nvk_load_ttu_diag_addr(b, true);

   nir_push_if(b, rq_load_var(b, index, vars->incomplete));
   {
      rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);

      nir_def *base = rq_load_var(b, index, vars->root_bvh_base);
      nir_def *cull_mask = rq_load_var(b, index, vars->cull_mask);
      nir_def *flags = rq_load_var(b, index, vars->flags);

      emit_ttu_diag_inc(b, diag_addr, 0); /* root_tlas */
      if (diag_addr) {
         nir_push_if(b, nir_ieq_imm(b, cull_mask, 0));
         emit_ttu_diag_inc(b, diag_addr, 3); /* fail_mask0 */
         nir_pop_if(b, NULL);
      }

      nir_push_if(b, nir_iand(b, nir_iand(b, nir_ine_imm(b, base, 0),
                                             nir_ine_imm(b, cull_mask, 0)),
                                 nir_inot(b, nir_test_mask(b, flags, SpvRayFlagsSkipTrianglesKHRMask))));
      {
         nir_def *ttu_hdr = nir_load_global(b, 2, 32,
                                            nir_iadd_imm(b, base, offsetof(struct nvk_bvh_header, ttu_root)),
                                            .align_mul = 4);
         nir_def *root = nir_channel(b, ttu_hdr, 0);
         nir_def *inv = nir_channel(b, ttu_hdr, 1);
         nir_def *inv_err = nir_iand_imm(b, inv, ~NVK_TTU_FLAG_FORCE_OPAQUE_ONLY);
         nir_def *valid = nir_iand(b, nir_ine_imm(b, root, 0),
                                      nir_ieq_imm(b, inv_err, 0));

         if (diag_addr) {
            nir_push_if(b, nir_inot(b, valid));
            emit_ttu_diag_inc(b, diag_addr, 4); /* fail_valid */
            nir_pop_if(b, NULL);
         }

         nir_push_if(b, valid);
         {
            emit_ttu_diag_inc(b, diag_addr, 6); /* ttu_invoked */
            nir_def *ptr = nir_iadd(b, base, nir_u2u64(b, root));
            nir_def *origin = rq_load_var(b, index, vars->origin);
            nir_def *dir = rq_load_var(b, index, vars->direction);
            nir_def *tmin = rq_load_var(b, index, vars->tmin);
            nir_def *tmax = rq_load_var(b, index, vars->closest.t);
            nir_def *cull_back = nir_test_mask(b, flags, SpvRayFlagsCullBackFacingTrianglesKHRMask);
            nir_def *cull_front = nir_test_mask(b, flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask);
            nir_def *hw_cull_ok = nir_inot(b, nir_iand(b, cull_back, cull_front));
            nir_def *face_cull = nir_bcsel(b, hw_cull_ok,
                                           nir_iand_imm(b, flags, 0x30u),
                                           nir_imm_int(b, 0));
            nir_def *needs_fo = nir_test_mask(b, inv, NVK_TTU_FLAG_FORCE_OPAQUE_ONLY);
            nir_def *auto_confirm = nir_test_mask(b, flags, NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES);
            nir_def *all_opaque = nir_ior(b, nir_inot(b, needs_fo),
                                          nvk_ray_flag_force_opaque(b, flags));
            all_opaque = nir_iand(b, all_opaque, nir_inot(b, nvk_ray_flag_force_not_opaque(b, flags)));
            all_opaque = nir_iand(b, all_opaque, nvk_ray_flag_no_cull_opaque(b, flags));
            nir_def *auto_all_opq = nir_iand(b, auto_confirm,
                                             nir_iand(b, nvk_ray_flag_no_cull_opaque(b, flags),
                                                         nvk_ray_flag_no_cull_no_opaque(b, flags)));
            nir_def *eff_all_opaque = nir_ior(b, all_opaque, auto_all_opq);
            nir_def *use_term = nir_iand(b, eff_all_opaque,
                                         nir_iand(b, nvk_ray_flag_terminate_on_first_hit(b, flags),
                                                  hw_cull_ok));

            if (vars->ttu_single_shot && !diag_addr) {
               /* Constant OpaqueKHR (or auto-confirm), no CullOpaque/NoOpaque, and valid HW face cull:
                * GB205 hardware TTU handles 100% of culling, FLIP_FACING, and opacity in a single trace
                * with zero retry loop and full NIR DCE of any unused instance/triangle loads. */
               const struct nvk_ttu_hit hit = nvk_ttu_trace(
                  b, ptr, origin, dir, tmin, tmax, cull_mask, use_term, face_cull);
               nir_def *ok = nir_iand(b, hit.hit,
                             nir_iand(b, hit.direct,
                             nir_iand(b, nir_fge(b, hit.t, tmin),
                                         nir_flt(b, hit.t, tmax))));
               nir_push_if(b, ok);
               {
                  nir_def *start = nvk_load_node_data(b, base, NULL,
                                                      offsetof(struct nvk_bvh_header, leaf_nodes_offset));
                  nir_def *rel = nir_iadd(b, start, nir_imul_imm(b, hit.instance,
                                          sizeof(struct nvk_bvh_instance_node)));
                  nir_def *inst = nir_iadd(b, base, nir_u2u64(b, rel));
                  nir_def *sbt = nvk_load_node_data(b, inst, NULL,
                                                    offsetof(struct nvk_bvh_instance_node, sbt_offset_and_flags));
                  nir_def *blas = nir_load_global(b, 1, 64, inst, .align_mul = 8);
                  nir_def *leaves = nvk_load_node_data(b, blas, NULL,
                                                       offsetof(struct nvk_bvh_header, leaf_nodes_offset));
                  nir_def *pos = nir_iadd(b, leaves, nir_imul_imm(b, hit.prim,
                                          sizeof(struct nvk_bvh_triangle_node)));
                  nir_def *tri = nir_iadd(b, blas, nir_u2u64(b, pos));
                  nir_def *prim_id = nvk_load_node_data(b, tri, NULL,
                     offsetof(struct nvk_bvh_triangle_node, primitive_id));
                  nir_def *geom_flags = nvk_load_node_data(b, tri, NULL,
                     offsetof(struct nvk_bvh_triangle_node, geometry_id_and_flags));

                  rq_store_var(b, index, vars->closest.instance_addr, inst, 0x1);
                  rq_store_var(b, index, vars->closest.sbt_offset_and_flags, sbt, 0x1);
                  rq_store_var(b, index, vars->closest.primitive_addr, tri, 0x1);
                  rq_store_var(b, index, vars->closest.primitive_id, prim_id, 0x1);
                  rq_store_var(b, index, vars->closest.geometry_id_and_flags, geom_flags, 0x1);
                  rq_store_var(b, index, vars->closest.barycentrics, hit.bary, 0x3);
                  rq_store_var(b, index, vars->closest.t, hit.t, 0x1);
                  rq_store_var(b, index, vars->closest.opaque, nir_imm_true(b), 0x1);
                  rq_store_var(b, index, vars->closest.frontface, hit.frontface, 0x1);
                  rq_store_var(b, index, vars->closest.intersection_type,
                               nir_imm_int(b, intersection_type_triangle), 0x1);
               }
               nir_pop_if(b, NULL);
            } else {
               nir_variable *ttu_tmin = nir_local_variable_create(b->impl, glsl_uint_type(), "ttu_tmin");
               nir_variable *ttu_skips = nir_local_variable_create(b->impl, glsl_uint_type(), "ttu_skips");
               nir_store_var(b, ttu_tmin, tmin, 0x1);
               nir_store_var(b, ttu_skips, nir_imm_int(b, 0), 0x1);

               nir_loop *inner = nir_push_loop(b);
               {
                  nir_loop_add_continue_construct(inner);
                  nir_def *cur_tmin = nir_load_var(b, ttu_tmin);
                  nir_def *skips = nir_load_var(b, ttu_skips);
                  const struct nvk_ttu_hit hit = nvk_ttu_trace(
                     b, ptr, origin, dir, cur_tmin, tmax, cull_mask, use_term, face_cull);
                  nir_push_if(b, nir_inot(b, hit.hit));
                  {
                     emit_ttu_diag_inc(b, diag_addr, 7); /* ttu_miss_done */
                     nir_jump(b, nir_jump_break);
                  }
                  nir_pop_if(b, NULL);

                  nir_def *count = nvk_load_node_data(b, base, NULL,
                                                      offsetof(struct nvk_bvh_header, instance_count));
                  nir_def *ok = nir_ult(b, hit.instance, count);
                  ok = nir_iand(b, ok, hit.direct);
                  ok = nir_iand(b, ok, nir_fge(b, hit.t, cur_tmin));
                  ok = nir_iand(b, ok, nir_flt(b, hit.t, tmax));
                  nir_push_if(b, nir_inot(b, ok));
                  {
                     emit_ttu_diag_inc(b, diag_addr, 11); /* ttu_fail_ok_bounds */
                     nir_jump(b, nir_jump_break);
                  }
                  nir_pop_if(b, NULL);

                  nir_def *start = nvk_load_node_data(b, base, NULL,
                                                      offsetof(struct nvk_bvh_header, leaf_nodes_offset));
                  nir_def *rel = nir_iadd(b, start, nir_imul_imm(b, hit.instance,
                                          sizeof(struct nvk_bvh_instance_node)));
                  nir_def *inst = nir_iadd(b, base, nir_u2u64(b, rel));
                  nir_def *sbt = nvk_load_node_data(b, inst, NULL,
                                                    offsetof(struct nvk_bvh_instance_node, sbt_offset_and_flags));
                  nir_def *frontface = hit.frontface;
                  nir_def *cull_disabled = nir_test_mask(b, sbt, NVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE);
                  nir_def *keep_face = nir_iand(b, nir_ior(b, hw_cull_ok, cull_disabled),
                                                nir_flt(b, tmin, hit.t));

                  nir_push_if(b, keep_face);
                  {
                     nir_def *blas = nir_load_global(b, 1, 64, inst, .align_mul = 8);
                     nir_def *n = nvk_load_node_data(b, blas, NULL,
                                                     offsetof(struct nvk_bvh_header, ttu_leaf_count));
                     nir_push_if(b, nir_uge(b, hit.prim, n));
                     {
                        emit_ttu_diag_inc(b, diag_addr, 12); /* ttu_fail_prim_bounds */
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);

                     nir_def *leaves = nvk_load_node_data(b, blas, NULL,
                                                          offsetof(struct nvk_bvh_header, leaf_nodes_offset));
                     nir_def *pos = nir_iadd(b, leaves, nir_imul_imm(b, hit.prim,
                                             sizeof(struct nvk_bvh_triangle_node)));
                     nir_def *tri = nir_iadd(b, blas, nir_u2u64(b, pos));
                     nir_def *prim_id = nvk_load_node_data(b, tri, NULL,
                        offsetof(struct nvk_bvh_triangle_node, primitive_id));
                     nir_def *geom_flags = nvk_load_node_data(b, tri, NULL,
                        offsetof(struct nvk_bvh_triangle_node, geometry_id_and_flags));

                     nir_def *geom_opaque = nir_iand(b,
                        nir_test_mask(b, geom_flags, NVK_GEOMETRY_OPAQUE),
                        nir_inot(b, nir_test_mask(b, geom_flags, NVK_GEOMETRY_OMM_TRANSPARENT)));
                     nir_def *inst_fo = nir_test_mask(b, sbt, NVK_INSTANCE_FORCE_OPAQUE);
                     nir_def *inst_no_fno = nir_test_mask(b, sbt, NVK_INSTANCE_NO_FORCE_NOT_OPAQUE);
                     nir_def *tri_opaque = nir_ior(b, inst_fo, nir_iand(b, inst_no_fno, geom_opaque));
                     tri_opaque = nir_bcsel(b, nvk_ray_flag_force_opaque(b, flags),
                                            nir_imm_true(b), tri_opaque);
                     tri_opaque = nir_bcsel(b, nvk_ray_flag_force_not_opaque(b, flags),
                                            nir_imm_false(b), tri_opaque);
                     nir_def *keep_opacity = nir_bcsel(b, tri_opaque,
                                                       nvk_ray_flag_no_cull_opaque(b, flags),
                                                       nvk_ray_flag_no_cull_no_opaque(b, flags));

                     /* In ttu_only mode, non-opaque hits are either skipped (standalone
                      * ray query with no confirm loop) or auto-confirmed (RT pipeline
                      * without AnyHit/Intersection shaders). */
                     nir_push_if(b, nir_iand(b, keep_opacity, nir_ior(b, tri_opaque, auto_confirm)));
                     {
                        rq_store_var(b, index, vars->closest.instance_addr, inst, 0x1);
                        rq_store_var(b, index, vars->closest.sbt_offset_and_flags, sbt, 0x1);
                        rq_store_var(b, index, vars->closest.primitive_addr, tri, 0x1);
                        rq_store_var(b, index, vars->closest.primitive_id, prim_id, 0x1);
                        rq_store_var(b, index, vars->closest.geometry_id_and_flags, geom_flags, 0x1);
                        rq_store_var(b, index, vars->closest.barycentrics, hit.bary, 0x3);
                        rq_store_var(b, index, vars->closest.t, hit.t, 0x1);
                        rq_store_var(b, index, vars->closest.opaque, tri_opaque, 0x1);
                        rq_store_var(b, index, vars->closest.frontface, frontface, 0x1);
                        rq_store_var(b, index, vars->closest.intersection_type,
                                     nir_imm_int(b, intersection_type_triangle), 0x1);
                        emit_ttu_diag_inc(b, diag_addr, 8); /* ttu_hit_done */
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);

                  nir_def *next_tmin = nir_iadd_imm(b, hit.t, 1);
                  nir_def *next_skips = nir_iadd_imm(b, skips, 1);
                  nir_push_if(b, nir_iand(b, nir_ult_imm(b, next_skips, NVK_TTU_ONLY_MAX_SKIPS),
                                             nir_flt(b, next_tmin, tmax)));
                  {
                     emit_ttu_diag_inc(b, diag_addr, 9); /* ttu_culled_retry */
                     nir_store_var(b, ttu_tmin, next_tmin, 0x1);
                     nir_store_var(b, ttu_skips, next_skips, 0x1);
                     nir_jump(b, nir_jump_continue);
                  }
                  nir_pop_if(b, NULL);

                  if (diag_addr) {
                     nir_push_if(b, nir_fge(b, next_tmin, tmax));
                     emit_ttu_diag_inc(b, diag_addr, 10); /* ttu_culled_tmax_done */
                     nir_push_else(b, NULL);
                     emit_ttu_diag_inc(b, diag_addr, 13); /* ttu_fail_max_skips */
                     nir_pop_if(b, NULL);
                  }
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_loop(b, inner);
            }
         }
         nir_pop_if(b, NULL);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   return nir_imm_false(b);
}

static nir_def *
lower_rq_proceed_ttu_cand(nir_builder *b, nir_def *index, struct ray_query_vars *vars)
{
   nir_def *diag_addr = nvk_load_ttu_diag_addr(b, true);
   nir_variable *yielded =
      nir_local_variable_create(b->impl, glsl_bool_type(), "ttu_cand_yield");
   nir_store_var(b, yielded, nir_imm_false(b), 0x1);

   nir_push_if(b, rq_load_var(b, index, vars->incomplete));
   {
      nir_def *base = rq_load_var(b, index, vars->root_bvh_base);
      nir_def *cull_mask = rq_load_var(b, index, vars->cull_mask);
      nir_def *flags = rq_load_var(b, index, vars->flags);
      nir_def *ok_ray = nir_iand(b, nir_iand(b, nir_ine_imm(b, base, 0),
                                                nir_ine_imm(b, cull_mask, 0)),
                                 nir_inot(b, nir_test_mask(b, flags, SpvRayFlagsSkipTrianglesKHRMask)));

      emit_ttu_diag_inc(b, diag_addr, 0); /* root_tlas */
      nir_push_if(b, ok_ray);
      {
         nir_def *root = nvk_load_node_data(b, base, NULL,
                                            offsetof(struct nvk_bvh_header, ttu_root));
         nir_def *inv = nvk_load_node_data(b, base, NULL,
                                           offsetof(struct nvk_bvh_header, ttu_invalid));
         nir_def *inv_err = nir_iand_imm(b, inv, ~NVK_TTU_FLAG_FORCE_OPAQUE_ONLY);
         nir_def *valid = nir_iand(b, nir_ine_imm(b, root, 0),
                                      nir_ieq_imm(b, inv_err, 0));

         if (diag_addr) {
            nir_push_if(b, nir_inot(b, valid));
            emit_ttu_diag_inc(b, diag_addr, 4); /* fail_valid */
            nir_pop_if(b, NULL);
         }

         nir_push_if(b, valid);
         {
            emit_ttu_diag_inc(b, diag_addr, 6); /* ttu_invoked */
            nir_def *ptr = nir_iadd(b, base, nir_u2u64(b, root));
            nir_def *origin = rq_load_var(b, index, vars->origin);
            nir_def *dir = rq_load_var(b, index, vars->direction);
            nir_def *tmin = rq_load_var(b, index, vars->tmin);
            nir_def *cull_back = nir_test_mask(b, flags, SpvRayFlagsCullBackFacingTrianglesKHRMask);
            nir_def *cull_front = nir_test_mask(b, flags, SpvRayFlagsCullFrontFacingTrianglesKHRMask);
            nir_def *hw_cull_ok = nir_inot(b, nir_iand(b, cull_back, cull_front));
            nir_def *face_cull = nir_bcsel(b, hw_cull_ok,
                                           nir_iand_imm(b, flags, 0x30u),
                                           nir_imm_int(b, 0));
            nir_def *needs_fo = nir_test_mask(b, inv, NVK_TTU_FLAG_FORCE_OPAQUE_ONLY);
            nir_def *auto_confirm = nir_test_mask(b, flags, NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES);
            nir_def *all_opaque = nir_ior(b, nir_inot(b, needs_fo),
                                          nvk_ray_flag_force_opaque(b, flags));
            all_opaque = nir_iand(b, all_opaque, nir_inot(b, nvk_ray_flag_force_not_opaque(b, flags)));
            all_opaque = nir_iand(b, all_opaque, nvk_ray_flag_no_cull_opaque(b, flags));
            nir_def *auto_all_opq = nir_iand(b, auto_confirm,
                                             nir_iand(b, nvk_ray_flag_no_cull_opaque(b, flags),
                                                         nvk_ray_flag_no_cull_no_opaque(b, flags)));
            nir_def *eff_all_opaque = nir_ior(b, all_opaque, auto_all_opq);
            nir_def *use_term = nir_iand(b, eff_all_opaque,
                                         nir_iand(b, nvk_ray_flag_terminate_on_first_hit(b, flags),
                                                  hw_cull_ok));

            nir_def *res_tmin = rq_load_var(b, index, vars->trav.ttu_resume_tmin);
            nir_def *res_skips = rq_load_var(b, index, vars->trav.ttu_skips);
            nir_def *is_resuming = nir_ine_imm(b, res_tmin, 0);

            nir_variable *ttu_tmin = nir_local_variable_create(b->impl, glsl_uint_type(), "ttu_cand_tmin");
            nir_variable *ttu_skips = nir_local_variable_create(b->impl, glsl_uint_type(), "ttu_cand_skips");
            nir_store_var(b, ttu_tmin, nir_bcsel(b, is_resuming, res_tmin, tmin), 0x1);
            nir_store_var(b, ttu_skips, nir_bcsel(b, is_resuming, res_skips, nir_imm_int(b, 0)), 0x1);

            nir_loop *inner = nir_push_loop(b);
            {
               nir_loop_add_continue_construct(inner);
               nir_def *cur_tmin = nir_load_var(b, ttu_tmin);
               nir_def *skips = nir_load_var(b, ttu_skips);
               nir_def *tmax = rq_load_var(b, index, vars->closest.t);

               /* Fast post-confirm / max-skips exit with 0 TTU traces. */
               nir_push_if(b, nir_ior(b, nir_fge(b, cur_tmin, tmax),
                                         nir_uge_imm(b, skips, NVK_TTU_ONLY_MAX_SKIPS)));
               {
                  emit_ttu_diag_inc(b, diag_addr, 10); /* ttu_culled_tmax_done */
                  rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);

               const struct nvk_ttu_hit hit = nvk_ttu_trace(
                  b, ptr, origin, dir, cur_tmin, tmax, cull_mask, use_term, face_cull);
               nir_push_if(b, nir_inot(b, hit.hit));
               {
                  emit_ttu_diag_inc(b, diag_addr, 7); /* ttu_miss_done */
                  rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);

               nir_def *count = nvk_load_node_data(b, base, NULL,
                                                   offsetof(struct nvk_bvh_header, instance_count));
               nir_def *ok = nir_ult(b, hit.instance, count);
               ok = nir_iand(b, ok, hit.direct);
               ok = nir_iand(b, ok, nir_fge(b, hit.t, cur_tmin));
               ok = nir_iand(b, ok, nir_flt(b, hit.t, tmax));
               nir_push_if(b, nir_inot(b, ok));
               {
                  emit_ttu_diag_inc(b, diag_addr, 11); /* ttu_fail_ok_bounds */
                  rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
                  nir_jump(b, nir_jump_break);
               }
               nir_pop_if(b, NULL);

               nir_def *start = nvk_load_node_data(b, base, NULL,
                                                   offsetof(struct nvk_bvh_header, leaf_nodes_offset));
               nir_def *rel = nir_iadd(b, start, nir_imul_imm(b, hit.instance,
                                       sizeof(struct nvk_bvh_instance_node)));
               nir_def *inst = nir_iadd(b, base, nir_u2u64(b, rel));
               nir_def *sbt = nvk_load_node_data(b, inst, NULL,
                                                 offsetof(struct nvk_bvh_instance_node, sbt_offset_and_flags));
               nir_def *frontface = hit.frontface;
               nir_def *cull_disabled = nir_test_mask(b, sbt, NVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE);
               nir_def *keep_face = nir_iand(b, nir_ior(b, hw_cull_ok, cull_disabled),
                                             nir_flt(b, tmin, hit.t));

               nir_push_if(b, keep_face);
               {
                  nir_def *blas = nir_load_global(b, 1, 64, inst, .align_mul = 8);
                  nir_def *n = nvk_load_node_data(b, blas, NULL,
                                                  offsetof(struct nvk_bvh_header, ttu_leaf_count));
                  nir_push_if(b, nir_uge(b, hit.prim, n));
                  {
                     emit_ttu_diag_inc(b, diag_addr, 12); /* ttu_fail_prim_bounds */
                     rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
                     nir_jump(b, nir_jump_break);
                  }
                  nir_pop_if(b, NULL);

                  nir_def *leaves = nvk_load_node_data(b, blas, NULL,
                                                       offsetof(struct nvk_bvh_header, leaf_nodes_offset));
                  nir_def *pos = nir_iadd(b, leaves, nir_imul_imm(b, hit.prim,
                                          sizeof(struct nvk_bvh_triangle_node)));
                  nir_def *tri = nir_iadd(b, blas, nir_u2u64(b, pos));
                  nir_def *prim_id = nvk_load_node_data(b, tri, NULL,
                     offsetof(struct nvk_bvh_triangle_node, primitive_id));
                  nir_def *geom_flags = nvk_load_node_data(b, tri, NULL,
                     offsetof(struct nvk_bvh_triangle_node, geometry_id_and_flags));

                  nir_def *geom_opaque = nir_iand(b,
                     nir_test_mask(b, geom_flags, NVK_GEOMETRY_OPAQUE),
                     nir_inot(b, nir_test_mask(b, geom_flags, NVK_GEOMETRY_OMM_TRANSPARENT)));
                  nir_def *inst_fo = nir_test_mask(b, sbt, NVK_INSTANCE_FORCE_OPAQUE);
                  nir_def *inst_no_fno = nir_test_mask(b, sbt, NVK_INSTANCE_NO_FORCE_NOT_OPAQUE);
                  nir_def *tri_opaque = nir_ior(b, inst_fo, nir_iand(b, inst_no_fno, geom_opaque));
                  tri_opaque = nir_bcsel(b, nvk_ray_flag_force_opaque(b, flags),
                                         nir_imm_true(b), tri_opaque);
                  tri_opaque = nir_bcsel(b, nvk_ray_flag_force_not_opaque(b, flags),
                                         nir_imm_false(b), tri_opaque);
                  nir_def *keep_opacity = nir_bcsel(b, tri_opaque,
                                                    nvk_ray_flag_no_cull_opaque(b, flags),
                                                    nvk_ray_flag_no_cull_no_opaque(b, flags));

                  nir_push_if(b, keep_opacity);
                  {
                     nir_push_if(b, nir_ior(b, tri_opaque, auto_confirm));
                     {
                        rq_store_var(b, index, vars->closest.instance_addr, inst, 0x1);
                        rq_store_var(b, index, vars->closest.sbt_offset_and_flags, sbt, 0x1);
                        rq_store_var(b, index, vars->closest.primitive_addr, tri, 0x1);
                        rq_store_var(b, index, vars->closest.primitive_id, prim_id, 0x1);
                        rq_store_var(b, index, vars->closest.geometry_id_and_flags, geom_flags, 0x1);
                        rq_store_var(b, index, vars->closest.barycentrics, hit.bary, 0x3);
                        rq_store_var(b, index, vars->closest.t, hit.t, 0x1);
                        rq_store_var(b, index, vars->closest.opaque, tri_opaque, 0x1);
                        rq_store_var(b, index, vars->closest.frontface, frontface, 0x1);
                        rq_store_var(b, index, vars->closest.intersection_type,
                                     nir_imm_int(b, intersection_type_triangle), 0x1);
                        emit_ttu_diag_inc(b, diag_addr, 8); /* ttu_hit_done */
                        rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
                        nir_jump(b, nir_jump_break);
                     }
                     nir_push_else(b, NULL);
                     {
                        rq_store_var(b, index, vars->candidate.instance_addr, inst, 0x1);
                        rq_store_var(b, index, vars->candidate.sbt_offset_and_flags, sbt, 0x1);
                        rq_store_var(b, index, vars->candidate.primitive_addr, tri, 0x1);
                        rq_store_var(b, index, vars->candidate.primitive_id, prim_id, 0x1);
                        rq_store_var(b, index, vars->candidate.geometry_id_and_flags, geom_flags, 0x1);
                        rq_store_var(b, index, vars->candidate.barycentrics, hit.bary, 0x3);
                        rq_store_var(b, index, vars->candidate.t, hit.t, 0x1);
                        rq_store_var(b, index, vars->candidate.opaque, nir_imm_false(b), 0x1);
                        rq_store_var(b, index, vars->candidate.frontface, frontface, 0x1);
                        rq_store_var(b, index, vars->candidate.intersection_type,
                                     nir_imm_int(b, intersection_type_triangle), 0x1);
                        rq_store_var(b, index, vars->trav.ttu_resume_tmin,
                                     nir_iadd_imm(b, hit.t, 1), 0x1);
                        rq_store_var(b, index, vars->trav.ttu_skips,
                                     nir_iadd_imm(b, skips, 1), 0x1);
                        nir_store_var(b, yielded, nir_imm_true(b), 0x1);
                        nir_jump(b, nir_jump_break);
                     }
                     nir_pop_if(b, NULL);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_pop_if(b, NULL);

               nir_def *next_tmin = nir_iadd_imm(b, hit.t, 1);
               nir_def *next_skips = nir_iadd_imm(b, skips, 1);
               nir_push_if(b, nir_iand(b, nir_ult_imm(b, next_skips, NVK_TTU_ONLY_MAX_SKIPS),
                                          nir_flt(b, next_tmin, tmax)));
               {
                  emit_ttu_diag_inc(b, diag_addr, 9); /* ttu_culled_retry */
                  nir_store_var(b, ttu_tmin, next_tmin, 0x1);
                  nir_store_var(b, ttu_skips, next_skips, 0x1);
                  nir_jump(b, nir_jump_continue);
               }
               nir_pop_if(b, NULL);

               if (diag_addr) {
                  nir_push_if(b, nir_fge(b, next_tmin, tmax));
                  emit_ttu_diag_inc(b, diag_addr, 10); /* ttu_culled_tmax_done */
                  nir_push_else(b, NULL);
                  emit_ttu_diag_inc(b, diag_addr, 13); /* ttu_fail_max_skips */
                  nir_pop_if(b, NULL);
               }
               rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
               nir_jump(b, nir_jump_break);
            }
            nir_pop_loop(b, inner);
         }
         nir_push_else(b, NULL);
         {
            rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
         }
         nir_pop_if(b, NULL);
      }
      nir_push_else(b, NULL);
      {
         rq_store_var(b, index, vars->incomplete, nir_imm_false(b), 0x1);
      }
      nir_pop_if(b, NULL);
   }
   nir_pop_if(b, NULL);

   return nir_load_var(b, yielded);
}

static nir_def *
lower_rq_proceed(nir_builder *b, nir_def *index, struct ray_query_vars *vars,
                 bool gb205_ttu)
{
   if (vars->ttu_only)
      return lower_rq_proceed_ttu_only(b, index, vars);
   if (vars->ttu_cand_only)
      return lower_rq_proceed_ttu_cand(b, index, vars);

   nir_variable *inv_dir =
      nir_local_variable_create(b->impl, glsl_vector_type(GLSL_TYPE_FLOAT, 3), "rq_inv_dir");
   if (!gb205_ttu)
      nir_store_var(b, inv_dir, nir_frcp(b, rq_load_var(b, index, vars->trav.direction)), 0x7);

   struct nvk_ray_traversal_vars trav_vars = {
      .tmax = rq_deref_var(b, index, vars->closest.t),
      .origin = rq_deref_var(b, index, vars->trav.origin),
      .dir = rq_deref_var(b, index, vars->trav.direction),
      .inv_dir = nir_build_deref_var(b, inv_dir),
      .bvh_base = rq_deref_var(b, index, vars->trav.bvh_base),
      .current_node = rq_deref_var(b, index, vars->trav.current_node),
      .stack_ptr = rq_deref_var(b, index, vars->trav.stack_ptr),
      .stack_base = rq_deref_var(b, index, vars->trav.stack_base),
      .stack = rq_deref_var(b, index, vars->trav.stack),
      .instance_addr = rq_deref_var(b, index, vars->candidate.instance_addr),
      .sbt_offset_and_flags = rq_deref_var(b, index, vars->candidate.sbt_offset_and_flags),
      .ttu_resume_tmin = rq_deref_var(b, index, vars->trav.ttu_resume_tmin),
      .ttu_skips = rq_deref_var(b, index, vars->trav.ttu_skips),
   };

   struct traversal_data data = {
      .vars = vars,
      .index = index,
   };

   struct nvk_ray_traversal_args args = {
      .root_bvh_base = rq_load_var(b, index, vars->root_bvh_base),
      .flags = rq_load_var(b, index, vars->flags),
      .cull_mask = rq_load_var(b, index, vars->cull_mask),
      .origin = rq_load_var(b, index, vars->origin),
      .tmin = rq_load_var(b, index, vars->tmin),
      .dir = rq_load_var(b, index, vars->direction),
      .vars = trav_vars,
      .aabb_cb = handle_candidate_aabb,
      .triangle_cb = handle_candidate_triangle,
      .data = &data,
   };

   nir_push_if(b, rq_load_var(b, index, vars->incomplete));
   {
      nir_def *incomplete = nvk_build_ray_traversal(b, &args, gb205_ttu);
      rq_store_var(b, index, vars->incomplete,
                   nir_iand(b, rq_load_var(b, index, vars->incomplete), incomplete), 1);
   }
   nir_pop_if(b, NULL);

   return rq_load_var(b, index, vars->incomplete);
}

bool
nvk_nir_lower_ray_queries(nir_shader *shader, bool gb205_ttu)
{
   bool progress = false;
   struct hash_table *query_ht = _mesa_pointer_hash_table_create(NULL);
   struct hash_table *ttu_state_ht = _mesa_pointer_hash_table_create(NULL);
   const bool allow_ttu_only = gb205_ttu && !getenv("NVK_NO_TTU_ONLY");
   const bool allow_ttu_cand_only =
      allow_ttu_only && ttu_mixed_enabled() && ttu_cont_enabled() &&
      !getenv("NVK_NO_TTU_CAND_ONLY");
   const bool log_rq = diag_rq_on();
   uint32_t rq_init_cnt = 0;
   char rq_flags_buf[256];
   size_t rq_flags_off = 0;
   rq_flags_buf[0] = '\0';

   enum {
      RQ_HAS_OK_INIT = 1u << 0,
      RQ_HAS_BAD_INIT = 1u << 1,
      RQ_INIT_HAS_NON_OPAQUE = 1u << 2,
      RQ_HAS_CONFIRM = 1u << 3,
      RQ_HAS_GENERATE = 1u << 4,
      RQ_HAS_CAND_LOAD = 1u << 5,
      RQ_MISSING_SKIP_AABBS = 1u << 6,
      RQ_HAS_AUTO_CONFIRM = 1u << 7,
      RQ_NOT_SINGLE_SHOT = 1u << 8,
   };

   if (allow_ttu_only) {
      const uint32_t allowed =
         SpvRayFlagsOpaqueKHRMask |
         SpvRayFlagsNoOpaqueKHRMask |
         SpvRayFlagsTerminateOnFirstHitKHRMask |
         SpvRayFlagsSkipClosestHitShaderKHRMask |
         SpvRayFlagsCullBackFacingTrianglesKHRMask |
         SpvRayFlagsCullFrontFacingTrianglesKHRMask |
         SpvRayFlagsCullOpaqueKHRMask |
         SpvRayFlagsCullNoOpaqueKHRMask |
         SpvRayFlagsSkipTrianglesKHRMask |
         SpvRayFlagsSkipAABBsKHRMask |
         NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES;
      nir_foreach_function (function, shader) {
         if (!function->impl)
            continue;
         nir_foreach_block (block, function->impl) {
            nir_foreach_instr (instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
               if (!nir_intrinsic_is_ray_query(intrinsic->intrinsic))
                  continue;
               nir_deref_instr *d = nir_def_as_deref(intrinsic->src[0].ssa);
               if (d->deref_type == nir_deref_type_array)
                  d = nir_def_as_deref(d->parent.ssa);
               if (d->deref_type != nir_deref_type_var)
                  continue;
               struct hash_entry *e = _mesa_hash_table_search(ttu_state_ht, d->var);
               uintptr_t st = e ? (uintptr_t)e->data : 0u;
               switch (intrinsic->intrinsic) {
               case nir_intrinsic_rq_initialize:
                  if (nir_src_is_const(intrinsic->src[2])) {
                     uint32_t flags = nir_src_as_uint(intrinsic->src[2]);
                     if ((flags & ~allowed) == 0) {
                        st |= RQ_HAS_OK_INIT;
                        if (!(flags & SpvRayFlagsSkipAABBsKHRMask))
                           st |= RQ_MISSING_SKIP_AABBS;
                        if (flags & NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES)
                           st |= RQ_HAS_AUTO_CONFIRM;
                        bool force_opq = (flags & (SpvRayFlagsOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask)) != 0 &&
                                         (flags & SpvRayFlagsNoOpaqueKHRMask) == 0;
                        if (!force_opq && !(flags & NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES))
                           st |= RQ_INIT_HAS_NON_OPAQUE;
                        bool ss_opq = ((flags & SpvRayFlagsOpaqueKHRMask) != 0 &&
                                       (flags & (SpvRayFlagsNoOpaqueKHRMask | SpvRayFlagsCullOpaqueKHRMask)) == 0) ||
                                      ((flags & NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES) != 0 &&
                                       (flags & (SpvRayFlagsCullOpaqueKHRMask | SpvRayFlagsCullNoOpaqueKHRMask)) == 0);
                        bool both_cull = (flags & SpvRayFlagsCullBackFacingTrianglesKHRMask) != 0 &&
                                         (flags & SpvRayFlagsCullFrontFacingTrianglesKHRMask) != 0;
                        if (!ss_opq || both_cull)
                           st |= RQ_NOT_SINGLE_SHOT;
                     } else {
                        st |= RQ_HAS_BAD_INIT | RQ_NOT_SINGLE_SHOT;
                     }
                  } else if (nir_def_instr(intrinsic->src[2].ssa)->type == nir_instr_type_alu &&
                             nir_instr_as_alu(nir_def_instr(intrinsic->src[2].ssa))->op == nir_op_ior) {
                     st |= RQ_NOT_SINGLE_SHOT;
                     nir_alu_instr *alu = nir_instr_as_alu(nir_def_instr(intrinsic->src[2].ssa));
                     bool has_const = false;
                     uint32_t c_flags = 0u;
                     if (nir_src_is_const(alu->src[0].src)) {
                        c_flags = nir_src_comp_as_uint(alu->src[0].src, alu->src[0].swizzle[0]);
                        has_const = true;
                     } else if (nir_src_is_const(alu->src[1].src)) {
                        c_flags = nir_src_comp_as_uint(alu->src[1].src, alu->src[1].swizzle[0]);
                        has_const = true;
                     }
                     if (has_const && (c_flags & SpvRayFlagsSkipAABBsKHRMask) != 0 &&
                         (c_flags & ~allowed) == 0) {
                        st |= RQ_HAS_OK_INIT;
                        if (c_flags & NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES)
                           st |= RQ_HAS_AUTO_CONFIRM;
                        if (!(c_flags & SpvRayFlagsOpaqueKHRMask) &&
                            !(c_flags & NVK_RAY_FLAG_AUTO_CONFIRM_TRIANGLES))
                           st |= RQ_INIT_HAS_NON_OPAQUE;
                     } else {
                        st |= RQ_HAS_BAD_INIT;
                     }
                  } else {
                     st |= RQ_HAS_BAD_INIT;
                  }
                  break;
               case nir_intrinsic_rq_confirm_intersection:
                  st |= RQ_HAS_CONFIRM;
                  break;
               case nir_intrinsic_rq_generate_intersection:
                  st |= RQ_HAS_GENERATE;
                  break;
               case nir_intrinsic_rq_load:
                  if (!nir_intrinsic_committed(intrinsic))
                     st |= RQ_HAS_CAND_LOAD;
                  break;
               default:
                  break;
               }
               if (e)
                  e->data = (void *)st;
               else
                  _mesa_hash_table_insert(ttu_state_ht, d->var, (void *)st);
            }
         }
      }
   }

   nir_foreach_variable_in_list (var, &shader->variables) {
      if (!var->data.ray_query)
         continue;
      struct hash_entry *e = _mesa_hash_table_search(ttu_state_ht, var);
      uintptr_t st = e ? (uintptr_t)e->data : 0u;
      bool base_ok = allow_ttu_only &&
                     (st & RQ_HAS_OK_INIT) &&
                     !(st & (RQ_HAS_BAD_INIT | RQ_HAS_GENERATE));
      bool has_skip_aabbs = !(st & RQ_MISSING_SKIP_AABBS);
      bool ttu_only = base_ok &&
                      ((!(st & RQ_INIT_HAS_NON_OPAQUE) &&
                        (has_skip_aabbs || !(st & (RQ_HAS_CONFIRM | RQ_HAS_CAND_LOAD)))) ||
                       (has_skip_aabbs && !(st & (RQ_HAS_CONFIRM | RQ_HAS_CAND_LOAD))));
      bool ttu_cand_only = !ttu_only && allow_ttu_cand_only &&
                           base_ok && has_skip_aabbs;
      bool ttu_single_shot = ttu_only && !(st & RQ_NOT_SINGLE_SHOT);
      lower_ray_query_var(shader, var, query_ht, ttu_only, ttu_cand_only, ttu_single_shot);
      progress = true;
   }

   nir_foreach_function (function, shader) {
      if (!function->impl)
         continue;

      nir_builder builder = nir_builder_create(function->impl);

      nir_foreach_variable_in_list (var, &function->impl->locals) {
         if (!var->data.ray_query)
            continue;
         struct hash_entry *e = _mesa_hash_table_search(ttu_state_ht, var);
         uintptr_t st = e ? (uintptr_t)e->data : 0u;
         bool base_ok = allow_ttu_only &&
                        (st & RQ_HAS_OK_INIT) &&
                        !(st & (RQ_HAS_BAD_INIT | RQ_HAS_GENERATE));
         bool has_skip_aabbs = !(st & RQ_MISSING_SKIP_AABBS);
         bool ttu_only = base_ok &&
                         ((!(st & RQ_INIT_HAS_NON_OPAQUE) &&
                           (has_skip_aabbs || !(st & (RQ_HAS_CONFIRM | RQ_HAS_CAND_LOAD)))) ||
                          (has_skip_aabbs && !(st & (RQ_HAS_CONFIRM | RQ_HAS_CAND_LOAD))));
         bool ttu_cand_only = !ttu_only && allow_ttu_cand_only &&
                              base_ok && has_skip_aabbs;
         bool ttu_single_shot = ttu_only && !(st & RQ_NOT_SINGLE_SHOT);
         lower_ray_query_var(shader, var, query_ht, ttu_only, ttu_cand_only, ttu_single_shot);
         progress = true;
      }

      nir_foreach_block (block, function->impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrinsic = nir_instr_as_intrinsic(instr);
            if (!nir_intrinsic_is_ray_query(intrinsic->intrinsic))
               continue;

            nir_deref_instr *ray_query_deref = nir_def_as_deref(intrinsic->src[0].ssa);
            nir_def *index = NULL;

            if (ray_query_deref->deref_type == nir_deref_type_array) {
               index = ray_query_deref->arr.index.ssa;
               ray_query_deref = nir_def_as_deref(ray_query_deref->parent.ssa);
            }

            assert(ray_query_deref->deref_type == nir_deref_type_var);

            struct ray_query_vars *vars =
               (struct ray_query_vars *)_mesa_hash_table_search(query_ht, ray_query_deref->var)->data;

            builder.cursor = nir_before_instr(instr);

            nir_def *new_dest = NULL;
            switch (intrinsic->intrinsic) {
            case nir_intrinsic_rq_confirm_intersection:
               lower_rq_confirm_intersection(&builder, index, vars);
               break;
            case nir_intrinsic_rq_generate_intersection:
               lower_rq_generate_intersection(&builder, index, intrinsic, vars);
               break;
            case nir_intrinsic_rq_initialize:
               if (log_rq && rq_flags_off + 48 < sizeof(rq_flags_buf)) {
                  bool fc = nir_src_is_const(intrinsic->src[2]);
                  bool mc = nir_src_is_const(intrinsic->src[3]);
                  uint32_t fv = fc ? nir_src_as_uint(intrinsic->src[2]) : 0;
                  uint32_t mv = mc ? nir_src_as_uint(intrinsic->src[3]) : 0;
                  rq_flags_off += (size_t)snprintf(
                     rq_flags_buf + rq_flags_off, sizeof(rq_flags_buf) - rq_flags_off,
                     " #%u(f=%s:0x%x m=%s:0x%x)", rq_init_cnt,
                     fc ? "c" : "d", fv, mc ? "c" : "d", mv);
               }
               rq_init_cnt++;
               lower_rq_initialize(&builder, index, intrinsic, vars);
               break;
            case nir_intrinsic_rq_load:
               new_dest = lower_rq_load(&builder, index, intrinsic, vars);
               break;
            case nir_intrinsic_rq_proceed:
               new_dest = lower_rq_proceed(&builder, index, vars, gb205_ttu);
               break;
            case nir_intrinsic_rq_terminate:
               rq_store_var(&builder, index, vars->incomplete, nir_imm_false(&builder), 0x1);
               break;
            default:
               UNREACHABLE("Unsupported ray query intrinsic!");
            }

            if (new_dest)
               nir_def_rewrite_uses(&intrinsic->def, new_dest);

            nir_instr_remove(instr);
            nir_instr_free(instr);
            progress = true;
         }
      }

      nir_progress(true, function->impl, nir_metadata_none);
   }

   ralloc_free(query_ht);
   ralloc_free(ttu_state_ht);

   if (progress) {
      if (log_rq) {
         uint32_t idx = __atomic_fetch_add(&g_rq_diag_cnt, 1u, __ATOMIC_RELAXED);
         if (idx < 40u) {
            fprintf(stderr,
                    "[rq-diag #%u] stage=%u local=%ux%ux%u gb205_ttu=%d rq_init=%u%s\n",
                    idx, (unsigned)shader->info.stage,
                    shader->info.workgroup_size[0],
                    shader->info.workgroup_size[1],
                    shader->info.workgroup_size[2],
                    (int)gb205_ttu, rq_init_cnt, rq_flags_buf);
            fflush(stderr);
         }
      }
      NIR_PASS(_, shader, nir_lower_continue_constructs);
      NIR_PASS(_, shader, nir_lower_global_vars_to_local);
      NIR_PASS(_, shader, nir_lower_vars_to_ssa);

      NIR_PASS(_, shader, nir_opt_constant_folding);
      NIR_PASS(_, shader, nir_opt_dead_cf);
      NIR_PASS(_, shader, nir_opt_cse);
      NIR_PASS(_, shader, nir_opt_dce);
   }

   return progress;
}
