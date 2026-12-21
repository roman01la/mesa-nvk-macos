/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#include "nvk_wsi.h"
#include "nvk_device.h"
#include "nvk_instance.h"
#include "nvk_queue.h"
#include "nvkmd/nvkmd.h"
#include "wsi_common.h"

#include <stdlib.h>

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
nvk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

#ifdef __APPLE__
static struct vk_queue *
nvk_wsi_get_blit_queue(VkDevice _device)
{
   VK_FROM_HANDLE(nvk_device, dev, _device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);

   if (!dev->nvkmd)
      return NULL;

   const char *no_async = getenv("NVK_WSI_NO_ASYNC_BLIT");
   if (no_async && atoi(no_async) != 0)
      return NULL;

   simple_mtx_lock(&dev->wsi_blit_queue_mtx);
   if (dev->wsi_blit_queue != NULL) {
      struct vk_queue *q = &dev->wsi_blit_queue->vk;
      simple_mtx_unlock(&dev->wsi_blit_queue_mtx);
      return q;
   }

   uint32_t transfer_qfi = UINT32_MAX;
   for (uint32_t i = 0; i < pdev->queue_family_count; i++) {
      VkQueueFlags flags = pdev->queue_families[i].queue_flags;
      if ((flags & VK_QUEUE_TRANSFER_BIT) &&
          !(flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
         transfer_qfi = i;
         break;
      }
   }
   if (transfer_qfi == UINT32_MAX) {
      simple_mtx_unlock(&dev->wsi_blit_queue_mtx);
      return NULL;
   }

   /* Allocate a private COPY5 transfer queue at index_in_family == queue_count
    * so vkGetDeviceQueue() never returns it to the application, while
    * vkDeviceWaitIdle() and nvk_DestroyDevice() automatically manage it.
    * This lets GR0 start rendering Frame N+1 immediately while COPY5 streams
    * Frame N's swapchain image over USB4 into cached GART staging. */
   const uint32_t private_idx = pdev->queue_families[transfer_qfi].queue_count;
   const float priorities[8] = {
      1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
   };
   if (private_idx >= ARRAY_SIZE(priorities)) {
      simple_mtx_unlock(&dev->wsi_blit_queue_mtx);
      return NULL;
   }

   const VkDeviceQueueCreateInfo queue_create = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .pNext = NULL,
      .flags = 0,
      .queueFamilyIndex = transfer_qfi,
      .queueCount = private_idx + 1,
      .pQueuePriorities = priorities,
   };

   VkResult result = nvk_queue_create(dev, &queue_create, private_idx);
   if (result == VK_SUCCESS) {
      struct vk_queue *tail = list_last_entry(&dev->vk.queues,
                                              struct vk_queue, link);
      dev->wsi_blit_queue = container_of(tail, struct nvk_queue, vk);
      struct vk_queue *q = &dev->wsi_blit_queue->vk;
      simple_mtx_unlock(&dev->wsi_blit_queue_mtx);
      return q;
   }

   simple_mtx_unlock(&dev->wsi_blit_queue_mtx);
   return NULL;
}
#endif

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

#ifdef __APPLE__
   pdev->wsi_device.supports_scanout = true;
#else
   pdev->wsi_device.supports_scanout = false;
#endif
   pdev->wsi_device.supports_modifiers =
      pdev->vk.supported_extensions.table.EXT_image_drm_format_modifier;
#ifdef __APPLE__
   pdev->wsi_device.get_blit_queue = nvk_wsi_get_blit_queue;
#endif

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
