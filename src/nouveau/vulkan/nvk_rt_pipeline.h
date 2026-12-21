/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_KHR_ray_tracing_pipeline implementation for Mesa NVK.
 * Lowers RayGen / ClosestHit / AnyHit / Miss / Intersection / Callable stages
 * into a monolithic compute shader using NVK's existing BVH ray-query lowering
 * and Blackwell (sm_120) NAK backend.
 */
#ifndef NVK_RT_PIPELINE_H
#define NVK_RT_PIPELINE_H 1

#include "nvk_private.h"
#include "vk_pipeline.h"
#include "compiler/shader_enums.h"

struct nir_shader;
struct nvk_shader;

#define NVK_RT_HANDLE_SIZE      32u
#define NVK_RT_BASE_ALIGN       64u
#define NVK_RT_HIT_ATTRIB_SIZE  32u
#define NVK_RT_MAX_RECURSION    16u
#define NVK_RT_MAX_CALLABLE_DEPTH 8u

#define NVK_RT_GROUP_FLAG_PROCEDURAL (1u << 0)

struct nvk_rt_group_handle {
   uint32_t general_or_chit;   /* 1-based global stage_id (0 = unused) */
   uint32_t any_hit;           /* 1-based global stage_id (0 = unused) */
   uint32_t intersection;      /* 1-based global stage_id (0 = unused) */
   uint32_t flags;             /* NVK_RT_GROUP_FLAG_* */
   uint32_t group_id;          /* 1-based group id */
   uint32_t reserved[3];
};
static_assert(sizeof(struct nvk_rt_group_handle) == NVK_RT_HANDLE_SIZE,
              "nvk_rt_group_handle must match shaderGroupHandleSize (32B)");

struct nvk_rt_stage {
   mesa_shader_stage stage;
   uint32_t stage_id;
   uint32_t stack_size;
   struct nir_shader *nir;
};

struct nvk_rt_group {
   VkRayTracingShaderGroupTypeKHR type;
   struct nvk_rt_group_handle handle;
};

struct nvk_rt_pipeline {
   struct vk_pipeline base;

   uint32_t stage_count;
   struct nvk_rt_stage *stages;

   uint32_t group_count;
   struct nvk_rt_group *groups;

   uint32_t max_recursion_depth;
   uint32_t default_stack_size;

   /* Compiled monolithic compute shader (NULL for pipeline libraries) */
   struct nvk_shader *shader;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_rt_pipeline, base.base, VkPipeline,
                               VK_OBJECT_TYPE_PIPELINE)

#endif /* NVK_RT_PIPELINE_H */
