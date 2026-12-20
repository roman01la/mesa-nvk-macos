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

/* 40 bytes */
struct nvk_bvh_header {
   vk_aabb bounds;

   uint32_t compacted_size;
   uint32_t serialization_size;
   uint32_t instance_count;
   uint32_t leaf_nodes_offset;
};

#define NVK_BVH_ROOT_NODE_OFFSET 40u
#define NVK_BVH_ROOT_NODE        (NVK_BVH_ROOT_NODE_OFFSET | nvk_bvh_node_internal)
#define NVK_BVH_INVALID_NODE     0xFFFFFFFFu

#define NVK_MAX_TLAS_DEPTH 32u
#define NVK_MAX_BLAS_DEPTH 32u

struct nvk_bvh_encode_args {
   VOID_REF intermediate_bvh;
   VOID_REF output_bvh;
   REF(vk_ir_header) header;
   uint32_t output_bvh_size;
   uint32_t leaf_node_count;
   uint32_t geometry_type;
   uint32_t pad;
};

#ifdef VULKAN
TYPE(nvk_bvh_header, 8);
TYPE(nvk_bvh_box_node, 4);
TYPE(nvk_bvh_triangle_node, 4);
TYPE(nvk_bvh_aabb_node, 4);
TYPE(nvk_bvh_instance_node, 8);
#endif

#endif /* NVK_BVH_DEFINES_H */
