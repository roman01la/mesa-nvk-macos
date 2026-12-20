/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_NV_optical_flow session interface for Mesa NVK.
 */

#ifndef NVK_OPTICAL_FLOW_H
#define NVK_OPTICAL_FLOW_H 1

#include "nvk_private.h"
#include "vk_object.h"

/* One source of truth for format enumeration, image and session creation. */
static inline VkOpticalFlowUsageFlagsNV
nvk_optical_flow_usage(VkFormat format)
{
   switch (format) {
   case VK_FORMAT_R8_UNORM:
   case VK_FORMAT_B8G8R8A8_UNORM:
   case VK_FORMAT_R8G8B8A8_UNORM:
      return VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV;
   case VK_FORMAT_R16G16_SINT:
      return VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV | VK_OPTICAL_FLOW_USAGE_HINT_BIT_NV;
   case VK_FORMAT_R8_UINT:
      return VK_OPTICAL_FLOW_USAGE_COST_BIT_NV;
   default:
      return 0;
   }
}

struct nvk_optical_flow_session {
   struct vk_object_base base;
   uint32_t width;
   uint32_t height;
   VkFormat image_format;
   uint32_t grid;
   uint32_t radius;
   VkOpticalFlowSessionCreateFlagsNV flags;
   VkDescriptorImageInfo bindings[5];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_optical_flow_session, base,
                               VkOpticalFlowSessionNV,
                               VK_OBJECT_TYPE_OPTICAL_FLOW_SESSION_NV)

#endif /* NVK_OPTICAL_FLOW_H */
