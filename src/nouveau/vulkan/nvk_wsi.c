/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_wsi.h"
#include "nvk_instance.h"
#include "nvkmd/nvkmd.h"
#include "wsi_common.h"

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
nvk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

VkResult
nvk_init_wsi(struct nvk_physical_device *pdev)
{
   VkResult result;

   int display_fd = -1;
   if (pdev->vk.instance->enabled_extensions.KHR_display)
      display_fd = nvkmd_pdev_get_drm_primary_fd(pdev->nvkmd);
   struct wsi_device_options wsi_options = {
#ifdef __APPLE__
      /* Use WSI_IMAGE_TYPE_CPU + WSI_SWAPCHAIN_BUFFER_BLIT on macOS Metal:
       * RTX 5070 renders to tiled GDDR7 VRAM, blits to DART linear staging,
       * and wsi_common_metal blits directly onto CAMetalLayer. */
      .sw_device = true,
#else
      .sw_device = false,
#endif
   };
   result = wsi_device_init(&pdev->wsi_device,
                            nvk_physical_device_to_handle(pdev),
                            nvk_wsi_proc_addr, &pdev->vk.instance->alloc,
                            display_fd,
                            &nvk_physical_device_instance(pdev)->drirc.options,
                            &wsi_options);
   if (result != VK_SUCCESS)
      return result;

   pdev->wsi_device.supports_scanout = false;
   pdev->wsi_device.supports_modifiers =
      pdev->vk.supported_extensions.table.EXT_image_drm_format_modifier;

   pdev->vk.wsi_device = &pdev->wsi_device;

#ifdef __APPLE__
   if (pdev->vk.instance->enabled_extensions.KHR_display)
      nvk_wsi_display_init(pdev);
#endif

   return result;
}

void
nvk_finish_wsi(struct nvk_physical_device *pdev)
{
#ifdef __APPLE__
   if (pdev->vk.instance->enabled_extensions.KHR_display)
      nvk_wsi_display_finish(pdev);
#endif
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->vk.instance->alloc);
}
