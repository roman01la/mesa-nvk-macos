/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_opacity_micromap object & build/copy interface for Mesa NVK.
 */

#ifndef NVK_MICROMAP_H
#define NVK_MICROMAP_H 1

#include "nvk_private.h"
#include "vk_object.h"

struct nvk_micromap {
   struct vk_object_base base;
   VkMicromapTypeEXT type;
   uint64_t addr;
   uint64_t size;
   uint64_t offset;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_micromap, base, VkMicromapEXT,
                               VK_OBJECT_TYPE_MICROMAP_EXT)

#endif /* NVK_MICROMAP_H */
