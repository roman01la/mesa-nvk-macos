/*
 * Copyright © 2021 Google
 * Copyright © 2023 Valve Corporation
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef NVK_BVH_DEFINES_H
#define NVK_BVH_DEFINES_H

#include "vk_bvh_defines.h"

#define NVK_GEOMETRY_OPAQUE          (1u << 31)
#define NVK_GEOMETRY_OMM_TRANSPARENT (1u << 27)

#define NVK_INSTANCE_FORCE_OPAQUE                 (1u << 31)
#define NVK_INSTANCE_NO_FORCE_NOT_OPAQUE          (1u << 30)
#define NVK_INSTANCE_TRIANGLE_FACING_CULL_DISABLE (1u << 29)
#define NVK_INSTANCE_TRIANGLE_FLIP_FACING         (1u << 28)

#define nvk_bvh_node_triangle 0u
#define nvk_bvh_node_internal 1u
#define nvk_bvh_node_instance 2u
#define nvk_bvh_node_aabb     3u

/* 48 bytes */
struct nvk_bvh_triangle_node {
   float coords[3][3];
   uint32_t padding;
   uint32_t primitive_id;
   /* flags in upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 32 bytes */
struct nvk_bvh_aabb_node {
   vk_aabb bounds;
   uint32_t primitive_id;
   /* flags in upper 4 bits */
   uint32_t geometry_id_and_flags;
};

/* 120 bytes */
struct nvk_bvh_instance_node {
   uint64_t bvh_ptr;

   /* lower 24 bits: custom instance index, upper 8 bits: visibility mask */
   uint32_t custom_instance_and_mask;
   /* lower 24 bits: sbt offset, upper 8 bits: packed instance flags */
   uint32_t sbt_offset_and_flags;

   mat3x4 wto_matrix;
   uint32_t padding;

   uint32_t instance_id;

   /* Row-major 3x4 object-to-world matrix */
   mat3x4 otw_matrix;
};

/* 56 bytes */
struct nvk_bvh_box_node {
   vk_aabb bounds[2];
   uint32_t children[2];
};

#define NVK_BVH_NODE_PREFETCH_SIZE 56u

/* 56 bytes, including the optional GB205 hardware layout descriptor. */
struct nvk_bvh_header {
   vk_aabb bounds;

   uint32_t compacted_size;
   uint32_t serialization_size;
   uint32_t instance_count;
   uint32_t leaf_nodes_offset;

   /* All offsets are relative to this header. A zero root selects the
    * portable traversal, including when copying a relocated structure. */
   uint32_t ttu_offset;
   uint32_t ttu_root;
   uint32_t ttu_invalid;
   uint32_t ttu_leaf_count;
};

/* Support up to 31 12-wide levels for deeply skewed PLOC/LBVH BLASes.
 * For 13..63 leaves, use_indirect is off so sort_buffer[0..1] provides
 * >= 4*N words (>= 52 >= 31 + N); for >= 64 leaves, sort_buffer[0] alone
 * holds 2*N words (>= 31 + N) and sort_buffer[1] holds >= 512 B (>= 31*16 B). */
#define NVK_TTU_LEVELS 31u
#define NVK_TTU_CLASSIFY 0xffffffffu
#define NVK_TTU_BUILD_ALL 0xfffffffeu
#define NVK_TTU_BUILD_TOP3 0xfffffffdu
#define NVK_TTU_FLAG_FORCE_OPAQUE_ONLY (1u << 31)
#define NVK_TTU_NODE_CAPACITY(n) ((n) <= 12u ? 1u : (((n) + 1u) / 2u + 12u))
#define NVK_TTU_TLAS_NODE_CAPACITY(n) ((n) <= 12u ? 1u : ((n) + 12u))

struct nvk_ttu_args {
   VOID_REF bvh;
   VOID_REF scratch;
   VOID_REF indirect;
   uint32_t leaf_count;
   uint32_t is_tlas;
   uint32_t level;
   uint32_t levels;
};

struct nvk_ttu_refit_args {
   VOID_REF bvh;
   VOID_REF ir;
   VOID_REF scratch;
   uint32_t leaf_count;
   uint32_t pass;
};

/* One identity TLAS enclosing each BLAS for hybrid traversal. */
#define NVK_TTU_WRAPPER_SIZE 0x780u
#define NVK_TTU_WRAPPER_ROOT 0x700u

#define NVK_BVH_ROOT_NODE_OFFSET 56u
#define NVK_BVH_ROOT_NODE        (NVK_BVH_ROOT_NODE_OFFSET | nvk_bvh_node_internal)
#define NVK_BVH_INVALID_NODE     0xFFFFFFFFu

/* LBVH splits on the 32-bit Morton key and, for duplicate keys, on
 * the sorted leaf index. Both instance and primitive counts fit in 24
 * bits. Traversal can have deferred siblings in both trees at once. */
#define NVK_MAX_TLAS_DEPTH (32u + 24u)
#define NVK_MAX_BLAS_DEPTH (32u + 24u)

struct nvk_bvh_encode_args {
   VOID_REF intermediate_bvh;
   VOID_REF output_bvh;
   REF(vk_ir_header) header;
   uint32_t output_bvh_size;
   uint32_t leaf_node_count;
   uint32_t geometry_type;
   uint32_t ttu_offset;
};

#ifdef VULKAN
TYPE(nvk_bvh_header, 8);
TYPE(nvk_bvh_box_node, 4);
TYPE(nvk_bvh_triangle_node, 4);
TYPE(nvk_bvh_aabb_node, 4);
TYPE(nvk_bvh_instance_node, 8);
#endif

#endif /* NVK_BVH_DEFINES_H */
