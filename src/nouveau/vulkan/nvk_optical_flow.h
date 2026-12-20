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

struct nvk_optical_flow_session {
   struct vk_object_base base;
   uint32_t width;
   uint32_t height;
   VkFormat image_format;
   VkOpticalFlowGridSizeFlagsNV output_grid_size;
   VkOpticalFlowGridSizeFlagsNV hint_grid_size;
   VkOpticalFlowSessionCreateFlagsNV flags;

   VkImageView view_input;
   VkImageView view_ref;
   VkImageView view_hint;
   VkImageView view_flow;
   VkImageView view_flow_backward;
   VkImageView view_cost;
   VkImageView view_cost_backward;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_optical_flow_session, base,
                               VkOpticalFlowSessionNV,
                               VK_OBJECT_TYPE_OPTICAL_FLOW_SESSION_NV)

#endif /* NVK_OPTICAL_FLOW_H */
