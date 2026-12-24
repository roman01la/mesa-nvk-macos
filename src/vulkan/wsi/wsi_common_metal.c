/*
 * Copyright 2024 Autodesk, Inc.
 *
 * SPDX-License-Identifier: MIT
 */

#include "vk_format.h"
#include "vk_instance.h"
#include "vk_physical_device.h"
#include "vk_util.h"

#include "util/cnd_monotonic.h"
#include "util/os_time.h"
#include "util/timespec.h"
#include "util/u_vector.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"
#include "wsi_common_metal_layer.h"

#include "vulkan/vulkan_core.h"

#include <assert.h>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif

struct wsi_metal {
   struct wsi_interface base;

   struct wsi_device *wsi;

   const VkAllocationCallbacks *alloc;
   VkPhysicalDevice physical_device;
};

static VkResult
wsi_metal_surface_get_support(VkIcdSurfaceBase *surface,
                                 struct wsi_device *wsi_device,
                                 uint32_t queueFamilyIndex,
                                 VkBool32* pSupported)
{
   *pSupported = true;
   return VK_SUCCESS;
}

static const VkPresentModeKHR present_modes[] = {
   VK_PRESENT_MODE_IMMEDIATE_KHR,
   VK_PRESENT_MODE_MAILBOX_KHR,
   VK_PRESENT_MODE_FIFO_KHR,
};

static VkResult
wsi_metal_surface_get_capabilities(VkIcdSurfaceBase *surface,
                                 struct wsi_device *wsi_device,
                                 VkSurfaceCapabilities2KHR* caps)
{
   VkIcdSurfaceMetal *metal_surface = (VkIcdSurfaceMetal *)surface;
   assert(metal_surface->pLayer);

   wsi_metal_layer_size(metal_surface->pLayer,
      &caps->surfaceCapabilities.currentExtent.width,
      &caps->surfaceCapabilities.currentExtent.height);

   if (!caps->surfaceCapabilities.currentExtent.width && !caps->surfaceCapabilities.currentExtent.height)
      caps->surfaceCapabilities.currentExtent.width = caps->surfaceCapabilities.currentExtent.height = UINT32_MAX;

   /* Force recommended 3 drawables, otherwise the OS frame pacing may slow
    * down presentation.
    */
   caps->surfaceCapabilities.minImageCount = 3;
   caps->surfaceCapabilities.maxImageCount = 3;

   caps->surfaceCapabilities.minImageExtent = (VkExtent2D) { 1, 1 };
   caps->surfaceCapabilities.maxImageExtent = (VkExtent2D) {
      wsi_device->maxImageDimension2D,
      wsi_device->maxImageDimension2D,
   };

   caps->surfaceCapabilities.supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
   caps->surfaceCapabilities.maxImageArrayLayers = 1;

   caps->surfaceCapabilities.supportedCompositeAlpha =
      VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR |
      VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR;

   VkImageUsageFlags image_usage = wsi_caps_get_image_usage();

   VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);
   if (pdevice->supported_extensions.EXT_attachment_feedback_loop_layout)
      image_usage |= VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT;

   VkImageUsageFlags2CreateInfoKHR *usage2 =
      vk_find_struct(caps->pNext, IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR);
   if (usage2) {
      usage2->usage = image_usage;
   } else {
      caps->surfaceCapabilities.supportedUsageFlags = image_usage;
   }

   VkSurfaceCapabilitiesPresentId2KHR *pid2 =
      vk_find_struct(caps->pNext, SURFACE_CAPABILITIES_PRESENT_ID_2_KHR);
   if (pid2)
      pid2->presentId2Supported = VK_TRUE;

   VkSurfaceCapabilitiesPresentWait2KHR *pwait2 =
      vk_find_struct(caps->pNext, SURFACE_CAPABILITIES_PRESENT_WAIT_2_KHR);
   if (pwait2)
      pwait2->presentWait2Supported = VK_TRUE;

   return VK_SUCCESS;
}

static VkResult
wsi_metal_surface_get_capabilities2(VkIcdSurfaceBase *surface,
                                       struct wsi_device *wsi_device,
                                       const void *info_next,
                                       VkSurfaceCapabilities2KHR* caps)
{
   assert(caps->sType == VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR);

   const VkSurfacePresentModeKHR *present_mode =
      (const VkSurfacePresentModeKHR *)vk_find_struct_const(info_next, SURFACE_PRESENT_MODE_KHR);

   VkResult result =
      wsi_metal_surface_get_capabilities(surface, wsi_device,
                                      caps);

   vk_foreach_struct(sType, ext, caps->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_SURFACE_PROTECTED_CAPABILITIES_KHR: {
         VkSurfaceProtectedCapabilitiesKHR *protected = ext;
         protected->supportsProtected = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_SCALING_CAPABILITIES_KHR: {
         /* TODO: support scaling */
         VkSurfacePresentScalingCapabilitiesKHR *scaling = ext;
         scaling->supportedPresentScaling = 0;
         scaling->supportedPresentGravityX = 0;
         scaling->supportedPresentGravityY = 0;
         scaling->minScaledImageExtent = caps->surfaceCapabilities.minImageExtent;
         scaling->maxScaledImageExtent = caps->surfaceCapabilities.maxImageExtent;
         break;
      }

      case VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR: {
         /* Unsupported, just report the input present mode. */
         VkSurfacePresentModeCompatibilityKHR *compat = ext;
         if (compat->pPresentModes) {
            if (compat->presentModeCount) {
               assert(present_mode);
               compat->pPresentModes[0] = present_mode->presentMode;
               compat->presentModeCount = 1;
            }
         } else {
            if (!present_mode)
               wsi_common_vk_warn_once("Use of VkSurfacePresentModeCompatibilityKHR "
                                       "without a VkSurfacePresentModeKHR set. This is an "
                                       "application bug.\n");
            compat->presentModeCount = 1;
         }
         break;
      }

      case VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT: {
         VkPresentTimingSurfaceCapabilitiesEXT *wait = ext;

         wait->presentStageQueries =
            VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT |
            VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
         wait->presentTimingSupported = VK_TRUE;
         wait->presentAtAbsoluteTimeSupported = VK_FALSE;
         wait->presentAtRelativeTimeSupported = VK_FALSE;
         break;
      }

      case VK_STRUCTURE_TYPE_SWAPCHAIN_FLAGS_SURFACE_CAPABILITIES_EXT: {
         VkSwapchainFlagsSurfaceCapabilitiesEXT *surface_caps = ext;
         VK_FROM_HANDLE(vk_physical_device, pdevice, wsi_device->pdevice);

         if (pdevice->supported_extensions.EXT_multisampled_render_to_swapchain)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT;
         if (pdevice->supported_extensions.KHR_bind_memory2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_SPLIT_INSTANCE_BIND_REGIONS_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_id2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_ID_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_present_wait2)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR;
         if (pdevice->supported_extensions.KHR_swapchain_mutable_format)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_MUTABLE_FORMAT_BIT_KHR;
         if (pdevice->supported_extensions.EXT_present_timing)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
         if (pdevice->supported_extensions.KHR_swapchain_maintenance1 ||
             pdevice->supported_extensions.EXT_swapchain_maintenance1)
            surface_caps->swapchainSupportedFlags |= VK_SWAPCHAIN_CREATE_DEFERRED_MEMORY_ALLOCATION_BIT_EXT;
      }
      break;

      default:
         /* Ignored */
         break;
      }
   }

   return result;
}

static const VkFormat available_surface_formats[] = {
   VK_FORMAT_B8G8R8A8_SRGB,
   VK_FORMAT_B8G8R8A8_UNORM,
   VK_FORMAT_R16G16B16A16_SFLOAT,
   VK_FORMAT_A2R10G10B10_UNORM_PACK32,
   VK_FORMAT_A2B10G10R10_UNORM_PACK32,
};

static const VkColorSpaceKHR available_surface_color_spaces[] = {
   VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
   VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT,
   VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT,
   VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT,
   VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT,
   VK_COLOR_SPACE_BT709_NONLINEAR_EXT,
   VK_COLOR_SPACE_BT2020_LINEAR_EXT,
   VK_COLOR_SPACE_HDR10_ST2084_EXT,
   VK_COLOR_SPACE_HDR10_HLG_EXT,
   VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT,
   VK_COLOR_SPACE_PASS_THROUGH_EXT,
   VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT,
};

static void
get_sorted_vk_formats(bool force_bgra8_unorm_first, VkFormat *sorted_formats)
{
   for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++)
      sorted_formats[i] = available_surface_formats[i];

   if (force_bgra8_unorm_first) {
      for (unsigned i = 0; i < ARRAY_SIZE(available_surface_formats); i++) {
         if (sorted_formats[i] == VK_FORMAT_B8G8R8A8_UNORM) {
            sorted_formats[i] = sorted_formats[0];
            sorted_formats[0] = VK_FORMAT_B8G8R8A8_UNORM;
            break;
         }
      }
   }
}

static VkResult
wsi_metal_surface_get_formats(VkIcdSurfaceBase *icd_surface,
                                 struct wsi_device *wsi_device,
                                 uint32_t* pSurfaceFormatCount,
                                 VkSurfaceFormatKHR* pSurfaceFormats)
{
   VK_FROM_HANDLE(vk_physical_device, pdev, wsi_device->pdevice);
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device->force_bgra8_unorm_first, sorted_formats);
   unsigned color_space_count =
      pdev->instance->enabled_extensions.EXT_swapchain_colorspace
         ? ARRAY_SIZE(available_surface_color_spaces)
         : 1u;

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      for (unsigned j = 0; j < color_space_count; j++) {
         vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
            f->format = sorted_formats[i];
            f->colorSpace = available_surface_color_spaces[j];
         }
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_metal_surface_get_formats2(VkIcdSurfaceBase *icd_surface,
                                  struct wsi_device *wsi_device,
                                  const void *info_next,
                                  uint32_t* pSurfaceFormatCount,
                                  VkSurfaceFormat2KHR* pSurfaceFormats)
{
   VK_FROM_HANDLE(vk_physical_device, pdev, wsi_device->pdevice);
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, pSurfaceFormats, pSurfaceFormatCount);

   VkFormat sorted_formats[ARRAY_SIZE(available_surface_formats)];
   get_sorted_vk_formats(wsi_device->force_bgra8_unorm_first, sorted_formats);
   unsigned color_space_count =
      pdev->instance->enabled_extensions.EXT_swapchain_colorspace
         ? ARRAY_SIZE(available_surface_color_spaces)
         : 1u;

   for (unsigned i = 0; i < ARRAY_SIZE(sorted_formats); i++) {
      for (unsigned j = 0; j < color_space_count; j++) {
         vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
            assert(f->sType == VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR);
            f->surfaceFormat.format = sorted_formats[i];
            f->surfaceFormat.colorSpace = available_surface_color_spaces[j];
         }
      }
   }

   return vk_outarray_status(&out);
}

static VkResult
wsi_metal_surface_get_present_modes(VkIcdSurfaceBase *surface,
                                       struct wsi_device *wsi_device,
                                       uint32_t* pPresentModeCount,
                                       VkPresentModeKHR* pPresentModes)
{
   if (pPresentModes == NULL) {
      *pPresentModeCount = ARRAY_SIZE(present_modes);
      return VK_SUCCESS;
   }

   *pPresentModeCount = MIN2(*pPresentModeCount, ARRAY_SIZE(present_modes));
   typed_memcpy(pPresentModes, present_modes, *pPresentModeCount);

   return *pPresentModeCount < ARRAY_SIZE(present_modes) ? VK_INCOMPLETE : VK_SUCCESS;
}

static VkResult
wsi_metal_surface_get_present_rectangles(VkIcdSurfaceBase *surface,
                                            struct wsi_device *wsi_device,
                                            uint32_t* pRectCount,
                                            VkRect2D* pRects)
{
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);

   vk_outarray_append_typed(VkRect2D, &out, rect) {
      /* We don't know a size so just return the usual "I don't know." */
      *rect = (VkRect2D) {
         .offset = { 0, 0 },
         .extent = { UINT32_MAX, UINT32_MAX },
      };
   }

   return vk_outarray_status(&out);
}

struct wsi_metal_swapchain;

struct wsi_metal_blit_cb_ctx {
   struct wsi_metal_swapchain *chain;
   uint32_t image_index;
};

struct wsi_metal_present_item {
   uint32_t image_index;
   uint64_t present_id;
   uint64_t timing_serial;
   bool want_pid;
   bool want_timing;
};

struct wsi_metal_image {
   struct wsi_image base;
   CAMetalDrawable *drawable;
   void *mtl_buffer;
   bool present_pending;
   struct wsi_metal_blit_cb_ctx blit_cb_ctx;
};

struct wsi_metal_present_info {
   /* Present info is ref-counted so that, if a lingering present handler is
    * waiting to execute after the swapchain is freed, we can defer freeing it
    * until after we are done. */
   int ref_count;
   mtx_t mutex;

   struct u_cnd_monotonic present_id_cond;
   uint64_t present_id;
   struct wsi_metal_swapchain *chain;
};

struct wsi_metal_swapchain {
   struct wsi_swapchain base;

   VkExtent2D extent;
   VkFormat vk_format;

   VkIcdSurfaceMetal *surface;

   struct wsi_metal_layer_blit_context *blit_context;
   struct wsi_metal_present_info *present_info;

   uint32_t current_image_index;

   /* VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR */
   bool opaque_composition;

   struct wsi_image_timing_request timing_request;

   mtx_t present_mutex;
   struct u_cnd_monotonic present_cond;
   pthread_t present_thread;
   bool present_sync_init;
   bool present_thread_started;
   bool present_stop;
   bool cache_mtl_buffers;
   uint32_t metal_blits_in_flight;
   struct wsi_metal_present_item *present_queue;
   uint32_t present_head;
   uint32_t present_tail;
   uint32_t present_count;
   uint32_t present_capacity;

   struct wsi_metal_image images[0];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(wsi_metal_swapchain, base.base, VkSwapchainKHR,
                               VK_OBJECT_TYPE_SWAPCHAIN_KHR)

static struct wsi_metal_present_info *
wsi_metal_create_present_info()
{
   /* Per spec, we cannot use user-provided allocator callbacks from a thread.
    * Since we may free from a lingering present handler, we need to use the
    * default callbacks instead. */
   const VkAllocationCallbacks *allocator = vk_default_allocator();

   struct wsi_metal_present_info *info =
      vk_zalloc(allocator, sizeof(struct wsi_metal_present_info),
                alignof(struct wsi_metal_present_info),
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (info == NULL)
      return NULL;

   int ret = mtx_init(&info->mutex, mtx_plain);
   if (ret != thrd_success) {
      vk_free(allocator, info);
      return NULL;
   }

   ret = u_cnd_monotonic_init(&info->present_id_cond);
   if (ret != thrd_success) {
      mtx_destroy(&info->mutex);
      vk_free(allocator, info);
      return NULL;
   }

   info->ref_count = 1;
   return info;
}

static void
wsi_metal_release_present_info(struct wsi_metal_present_info *info)
{
   int ref_count = p_atomic_dec_return(&info->ref_count);
   assert(ref_count >= 0);

   if (ref_count)
      return;

   mtx_destroy(&info->mutex);
   u_cnd_monotonic_destroy(&info->present_id_cond);

   /* See `wsi_metal_alloc_present_info` */
   vk_free(vk_default_allocator(), info);
}

static void
wsi_metal_retain_present_info(struct wsi_metal_present_info *info)
{
   p_atomic_inc(&info->ref_count);
}

static struct wsi_image *
wsi_metal_swapchain_get_wsi_image(struct wsi_swapchain *wsi_chain,
                                     uint32_t image_index)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;
   return &chain->images[image_index].base;
}

static VkResult
wsi_cmd_blit_image_to_image(const struct wsi_swapchain *chain,
                            const struct wsi_image_info *info,
                            struct wsi_image *image)
{
   /* Should only be called from non-software backends */
   assert(!chain->wsi->sw);
   
   const struct wsi_device *wsi = chain->wsi;
   const struct wsi_metal_swapchain *metal_chain =
      container_of(chain, struct wsi_metal_swapchain, base);
   struct wsi_metal_image *metal_image = container_of(image, struct wsi_metal_image, base);
   VkResult result;
   int queue_count = chain->blit.queue != NULL ? 1 : wsi->queue_family_count;

   for (uint32_t i = 0; i < queue_count; i++) {
      if (!chain->cmd_pools[i])
         continue;

      /* We need to cycle command buffers since the MTLTexture backing the presentable
       * VkImage changes every time it's acquired. We only have one command buffer
       * per blit since we only submit to a single queue which is the blit queue. */
      wsi->FreeCommandBuffers(chain->device, chain->cmd_pools[i], 1u,
                              &image->blit.cmd_buffers[i + queue_count]);

      /* Store the command buffer in flight */
      image->blit.cmd_buffers[i + queue_count] = image->blit.cmd_buffers[i];

      const VkCommandBufferAllocateInfo cmd_buffer_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
         .pNext = NULL,
         .commandPool = chain->cmd_pools[i],
         .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
         .commandBufferCount = 1,
      };
      result = wsi->AllocateCommandBuffers(chain->device, &cmd_buffer_info,
                                          &image->blit.cmd_buffers[i]);
      if (result != VK_SUCCESS)
         return result;

      const VkCommandBufferBeginInfo begin_info = {
         .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      wsi->BeginCommandBuffer(image->blit.cmd_buffers[i], &begin_info);

      VkImageMemoryBarrier img_mem_barriers[] = {
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = NULL,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image->image,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = 0,
               .levelCount = 1,
               .baseArrayLayer = 0,
               .layerCount = 1,
            },
         },
         {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = NULL,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image->blit.image,
            .subresourceRange = {
               .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
               .baseMipLevel = 0,
               .levelCount = 1,
               .baseArrayLayer = 0,
               .layerCount = 1,
            },
         },
      };
      const uint32_t img_mem_barrier_count = 2;
      wsi->CmdPipelineBarrier(image->blit.cmd_buffers[i],
                              VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0,
                              0, NULL,
                              0, NULL,
                              img_mem_barrier_count, img_mem_barriers);

      const VkImageSubresourceLayers subresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      };

      const VkOffset3D extent = {
         .x = info->create.extent.width,
         .y = info->create.extent.height,
         .z = 1,
      };
      const VkImageBlit2 image_blit = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
         .srcSubresource = subresource,
         .srcOffsets = { { .x = 0, .y = 0, .z = 0 }, extent },
         .dstSubresource = subresource,
         .dstOffsets = { { .x = 0, .y = 0, .z = 0 }, extent },
      };
      const VkBlitImageInfo2 blit_info = {
         .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
         .srcImage = image->image,
         .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .dstImage = image->blit.image,
         .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .regionCount = 1,
         .pRegions = &image_blit,
         .filter = VK_FILTER_NEAREST,
      };

      /* The reason we perform a blit instead of a copy is because we dropped
       * the alpha when setting up the Metal layer so we need to work around
       * that. This is due to a Metal bug.
       */
      wsi->metal.cmd_blit_image(image->blit.cmd_buffers[i], &blit_info,
                                metal_chain->opaque_composition);

      img_mem_barriers[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
      img_mem_barriers[0].dstAccessMask = 0;
      img_mem_barriers[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
      img_mem_barriers[0].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
      img_mem_barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      img_mem_barriers[1].dstAccessMask = 0;
      img_mem_barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      img_mem_barriers[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
      wsi->CmdPipelineBarrier(image->blit.cmd_buffers[i],
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                              0,
                              0, NULL,
                              0, NULL,
                              img_mem_barrier_count, img_mem_barriers);

      result = wsi->EndCommandBuffer(image->blit.cmd_buffers[i]);

      wsi->metal.encode_drawable_present(image->blit.cmd_buffers[i], metal_image->drawable);
   }

   return result;
}

static VkResult
wsi_metal_swapchain_acquire_next_image(struct wsi_swapchain *wsi_chain,
                                       const VkAcquireNextImageInfoKHR *info,
                                       uint32_t *image_index)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;

   if (wsi_chain->async_present) {
      struct timespec end_time;
      if (info->timeout != 0 && info->timeout != UINT64_MAX) {
         uint64_t abs_timeout = os_time_get_absolute_timeout(info->timeout);
         timespec_from_nsec(&end_time, abs_timeout);
      }

      mtx_lock(&chain->present_mutex);
      while (1) {
         for (uint32_t k = 0; k < chain->base.image_count; k++) {
            uint32_t i = (chain->current_image_index + k) % chain->base.image_count;
            struct wsi_metal_image *image = &chain->images[i];
            if (!image->base.acquired && !image->present_pending) {
               chain->current_image_index = (i + 1) % chain->base.image_count;
               *image_index = i;
               mtx_unlock(&chain->present_mutex);
               return VK_SUCCESS;
            }
         }

         if (info->timeout == 0) {
            mtx_unlock(&chain->present_mutex);
            return VK_NOT_READY;
         }

         int ret;
         if (info->timeout == UINT64_MAX) {
            ret = u_cnd_monotonic_wait(&chain->present_cond, &chain->present_mutex);
         } else {
            ret = u_cnd_monotonic_timedwait(&chain->present_cond,
                                            &chain->present_mutex,
                                            &end_time);
         }
         if (ret == thrd_timedout) {
            mtx_unlock(&chain->present_mutex);
            return VK_TIMEOUT;
         }
         if (ret != thrd_success) {
            mtx_unlock(&chain->present_mutex);
            return VK_ERROR_DEVICE_LOST;
         }
      }
   }

   struct timespec start_time, end_time;
   struct timespec rel_timeout;

   timespec_from_nsec(&rel_timeout, info->timeout);

   clock_gettime(CLOCK_MONOTONIC, &start_time);
   timespec_add(&end_time, &rel_timeout, &start_time);

   while (1) {
      /* Try to acquire an drawable. Unfortunately we might block for up to 1 second. */
      CAMetalDrawable *drawable = wsi_metal_layer_acquire_drawable(chain->surface->pLayer);
      if (drawable) {
         uint32_t i = (chain->current_image_index++) % chain->base.image_count;
         struct wsi_metal_image *image = &chain->images[i];
         *image_index = i;
         image->drawable = drawable;
         if (!wsi_chain->wsi->sw) {
            chain->base.wsi->metal.bind_drawable_to_vkimage(image->base.blit.image,
                                                            image->drawable);
            /* Since present images will only be backed by MTLTextures after acquisition,
             * we need to re-record the command buffer so it uses the new drawable. */
            wsi_cmd_blit_image_to_image(wsi_chain, &wsi_chain->image_info, &image->base);
         }
         return VK_SUCCESS;
      }

      /* Check for timeout. */
      struct timespec current_time;
      clock_gettime(CLOCK_MONOTONIC, &current_time);
      if (timespec_after(&current_time, &end_time))
         return VK_NOT_READY;
   }
}

static VkResult
wsi_metal_swapchain_release_images(struct wsi_swapchain *wsi_chain,
                                   uint32_t count, const uint32_t *indices)
{
   const struct wsi_device *wsi = wsi_chain->wsi;
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;
   const uint32_t queue_count = chain->base.blit.queue != NULL ? 1 :
                                wsi->queue_family_count;

   for (uint32_t idx = 0; idx < count; idx++) {
      struct wsi_metal_image *image = &chain->images[indices[idx]];

      if (!wsi->sw) {
         /* Free the command buffers recording the drawable present, in case
          * they retain any references */
         for (uint32_t queue_idx = 0; queue_idx < queue_count; queue_idx++) {
            wsi->FreeCommandBuffers(
               chain->base.device, chain->base.cmd_pools[queue_idx], 1u,
               &image->base.blit.cmd_buffers[queue_idx]);
            image->base.blit.cmd_buffers[queue_idx] = NULL;
         }
      }

      if (image->drawable) {
         wsi_metal_release_drawable(image->drawable);
         image->drawable = NULL;
      }
   }

   if (wsi_chain->async_present) {
      mtx_lock(&chain->present_mutex);
      u_cnd_monotonic_broadcast(&chain->present_cond);
      mtx_unlock(&chain->present_mutex);
   }

   return VK_SUCCESS;
}

static void
wsi_metal_swapchain_set_present_mode(struct wsi_swapchain *wsi_chain,
                                     VkPresentModeKHR mode)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   const bool immediate_mode =
      mode == VK_PRESENT_MODE_IMMEDIATE_KHR ||
      mode == VK_PRESENT_MODE_MAILBOX_KHR;
   wsi_metal_layer_set_immediate(chain->surface->pLayer, immediate_mode);
}

static void
wsi_metal_present_complete(void *present_info_ptr, uint64_t present_id, uint64_t presented_time_ns)
{
   struct wsi_metal_present_info *present_info = present_info_ptr;
   (void)presented_time_ns;

   mtx_lock(&present_info->mutex);
   if (present_id > present_info->present_id) {
      present_info->present_id = present_id;
      u_cnd_monotonic_broadcast(&present_info->present_id_cond);
   }
   mtx_unlock(&present_info->mutex);

   wsi_metal_release_present_info(present_info);
}

struct wsi_metal_timing_cb_ctx {
   struct wsi_metal_present_info *present_info;
   struct wsi_image *image;
   uint64_t timing_serial;
   uint64_t present_id;
   bool notify_present_id;
   bool notify_timing;
};

static void
wsi_metal_present_complete_ex(void *cb_ptr, uint64_t present_id, uint64_t presented_time_ns)
{
   struct wsi_metal_timing_cb_ctx *ctx = cb_ptr;
   struct wsi_metal_present_info *present_info = ctx->present_info;
   mtx_lock(&present_info->mutex);
   if (ctx->notify_present_id && present_id > present_info->present_id) {
      present_info->present_id = present_id;
      u_cnd_monotonic_broadcast(&present_info->present_id_cond);
   }
   struct wsi_metal_swapchain *chain = present_info->chain;
   if (chain && ctx->notify_timing && chain->base.present_timing.active) {
      uint64_t ts = presented_time_ns ? presented_time_ns : os_time_get_nano();
      wsi_swapchain_present_timing_notify_completion(&chain->base, ctx->timing_serial, ts, ctx->image);
   }
   mtx_unlock(&present_info->mutex);
   wsi_metal_release_present_info(present_info);
   free(ctx);
}

static void
wsi_metal_set_timing_request(struct wsi_swapchain *wsi_chain,
                             const struct wsi_image_timing_request *request)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   chain->timing_request = *request;
}

static void
wsi_metal_poll_timing_request(struct wsi_swapchain *wsi_chain)
{
   (void)wsi_chain;
}

static uint64_t
wsi_metal_poll_early_refresh(struct wsi_swapchain *wsi_chain, uint64_t *interval)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   uint64_t dur = wsi_metal_layer_get_refresh_period_ns(chain->surface->pLayer);
   if (interval)
      *interval = dur;
   return dur;
}

static void
wsi_metal_attach_presented_handler(struct wsi_metal_swapchain *chain,
                                   struct wsi_metal_image *image,
                                   CAMetalDrawable *drawable,
                                   uint64_t present_id,
                                   uint64_t timing_serial,
                                   bool want_pid,
                                   bool want_timing)
{
   if (!want_pid && !want_timing)
      return;

   struct wsi_metal_timing_cb_ctx *cb = malloc(sizeof(*cb));
   if (cb) {
      cb->present_info = chain->present_info;
      cb->image = &image->base;
      cb->timing_serial = timing_serial;
      cb->present_id = present_id;
      cb->notify_present_id = want_pid;
      cb->notify_timing = want_timing;
      wsi_metal_retain_present_info(chain->present_info);
      wsi_metal_layer_add_presented_handler(
         drawable, wsi_metal_present_complete_ex, cb, present_id);
   } else if (want_pid) {
      wsi_metal_retain_present_info(chain->present_info);
      wsi_metal_layer_add_presented_handler(
         drawable, wsi_metal_present_complete, chain->present_info,
         present_id);
   }
}

static void
wsi_metal_dump_frame_if_requested(struct wsi_metal_swapchain *chain,
                                  struct wsi_metal_image *image)
{
   static uint32_t s_dump_tick = 0;
   if ((++s_dump_tick & 31U) != 0U || access("/tmp/nvgpu_dump_frame", F_OK) != 0)
      return;

   unlink("/tmp/nvgpu_dump_frame");
   FILE *fp = fopen("/tmp/nvgpu_frame.ppm", "wb");
   if (fp && image->base.cpu_map) {
      uint32_t w = chain->extent.width, h = chain->extent.height;
      uint32_t pitch = image->base.row_pitches[0];
      bool is_bgra = (chain->vk_format == VK_FORMAT_B8G8R8A8_UNORM ||
                      chain->vk_format == VK_FORMAT_B8G8R8A8_SRGB);
      bool is_abgr10 = (chain->vk_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
      bool is_argb10 = (chain->vk_format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
      fprintf(fp, "P6\n%u %u\n255\n", w, h);
      uint8_t *row_rgb = malloc((size_t)w * 3U);
      if (row_rgb) {
         const uint8_t *base = (const uint8_t *)image->base.cpu_map;
         for (uint32_t y = 0; y < h; y++) {
            const uint8_t *src = base + (size_t)y * pitch;
            if (chain->base.blit.pack_422) {
               const uint32_t *pw = (const uint32_t *)src;
               for (uint32_t x = 0; x < w; x++) {
                  uint32_t wd = pw[x >> 1];
                  int Y  = (int)((wd >> ((x & 1u) ? 8u : 0u)) & 0xFFu);
                  int Co = ((int)((wd >> 16u) & 0xFFu) - 128) << 1;
                  int Cg = ((int)((wd >> 24u) & 0xFFu) - 128) << 1;
                  int t  = Y - (Cg >> 1);
                  int b  = t - (Co >> 1);
                  int r  = b + Co;
                  int g  = Cg + t;
                  row_rgb[x * 3 + 0] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
                  row_rgb[x * 3 + 1] = (uint8_t)(g < 0 ? 0 : (g > 255 ? 255 : g));
                  row_rgb[x * 3 + 2] = (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b));
               }
            } else if (is_abgr10 || is_argb10) {
               const uint32_t *px = (const uint32_t *)src;
               for (uint32_t x = 0; x < w; x++) {
                  uint32_t v = px[x];
                  uint8_t c0 = (uint8_t)((v & 0x3FFU) >> 2);
                  uint8_t c1 = (uint8_t)(((v >> 10) & 0x3FFU) >> 2);
                  uint8_t c2 = (uint8_t)(((v >> 20) & 0x3FFU) >> 2);
                  row_rgb[x * 3 + 0] = is_abgr10 ? c0 : c2;
                  row_rgb[x * 3 + 1] = c1;
                  row_rgb[x * 3 + 2] = is_abgr10 ? c2 : c0;
               }
            } else {
               for (uint32_t x = 0; x < w; x++) {
                  row_rgb[x * 3 + 0] = is_bgra ? src[x * 4 + 2] : src[x * 4 + 0];
                  row_rgb[x * 3 + 1] = src[x * 4 + 1];
                  row_rgb[x * 3 + 2] = is_bgra ? src[x * 4 + 0] : src[x * 4 + 2];
               }
            }
            fwrite(row_rgb, 1, (size_t)w * 3U, fp);
         }
         free(row_rgb);
      }
      fclose(fp);
      fprintf(stderr, "[wsi-dump] Captured %ux%u (fmt=%d) -> /tmp/nvgpu_frame.ppm\n",
              w, h, (int)chain->vk_format);
   } else if (fp) {
      fclose(fp);
   }
}

static bool
wsi_metal_fps_log_enabled(void)
{
   static int s_fps_log = -1;
   if (s_fps_log < 0)
      s_fps_log = (getenv("NVGPU_WSI_FPS_LOG") != NULL) ? 1 : 0;
   return s_fps_log != 0;
}

static void
wsi_metal_fps_log_record(struct wsi_metal_swapchain *chain, uint64_t t_blit0)
{
   if (!wsi_metal_fps_log_enabled())
      return;

   uint64_t t_now = os_time_get_nano();
   uint64_t blit_ns = t_now - t_blit0;
   static uint64_t s_win_start = 0, s_blit_sum = 0;
   static uint32_t s_frames = 0;
   if (s_win_start == 0) s_win_start = t_now;
   s_frames++;
   s_blit_sum += blit_ns;
   uint64_t dt = t_now - s_win_start;
   if (dt >= 2000000000ULL) {
      double fps = (double)s_frames * 1e9 / (double)dt;
      double avg_ms = (double)dt / (double)s_frames / 1e6;
      double blit_ms = (double)s_blit_sum / (double)s_frames / 1e6;
      fprintf(stderr, "[wsi-fps] %ux%u: %.1f FPS (%.2f ms/frame, metal_blit=%.2f ms, frames=%u)\n",
              chain->extent.width, chain->extent.height, fps, avg_ms, blit_ms, s_frames);
      s_win_start = t_now;
      s_frames = 0;
      s_blit_sum = 0;
   }
}

static void
wsi_metal_blit_completed(void *ctx_ptr)
{
   struct wsi_metal_blit_cb_ctx *cb = ctx_ptr;
   struct wsi_metal_swapchain *chain = cb->chain;

   mtx_lock(&chain->present_mutex);
   chain->images[cb->image_index].present_pending = false;
   if (chain->metal_blits_in_flight > 0)
      chain->metal_blits_in_flight--;
   u_cnd_monotonic_broadcast(&chain->present_cond);
   mtx_unlock(&chain->present_mutex);
}

static void *
wsi_metal_present_thread_main(void *arg)
{
   struct wsi_metal_swapchain *chain = arg;
   const struct wsi_device *wsi = chain->base.wsi;

#ifdef __APPLE__
   pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

   while (1) {
      mtx_lock(&chain->present_mutex);
      while (chain->present_count == 0 && !chain->present_stop)
         u_cnd_monotonic_wait(&chain->present_cond, &chain->present_mutex);

      if (chain->present_count == 0 && chain->present_stop) {
         mtx_unlock(&chain->present_mutex);
         break;
      }

      struct wsi_metal_present_item item = chain->present_queue[chain->present_head];
      chain->present_head = (chain->present_head + 1) % chain->present_capacity;
      chain->present_count--;
      mtx_unlock(&chain->present_mutex);

      struct wsi_metal_image *image = &chain->images[item.image_index];

      /* Wait for RTX 5070 GR0 + COPY5 USB4 staging copy off the app thread. */
      if (chain->base.fences[item.image_index] != VK_NULL_HANDLE) {
         wsi->WaitForFences(chain->base.device, 1,
                            &chain->base.fences[item.image_index],
                            true, ~0ull);
      }

      wsi_metal_dump_frame_if_requested(chain, image);

      /* Acquire CAMetalDrawable just-in-time so it is held only during the
       * ~0.2-0.5 ms Metal blit rather than across the entire GPU frame. */
      CAMetalDrawable *drawable =
         wsi_metal_layer_acquire_drawable(chain->surface->pLayer);
      if (!drawable) {
         if (item.want_pid) {
            mtx_lock(&chain->present_info->mutex);
            if (item.present_id > chain->present_info->present_id) {
               chain->present_info->present_id = item.present_id;
               u_cnd_monotonic_broadcast(&chain->present_info->present_id_cond);
            }
            mtx_unlock(&chain->present_info->mutex);
         }
         if (item.want_timing && chain->base.present_timing.active) {
            wsi_swapchain_present_timing_notify_completion(
               &chain->base, item.timing_serial, os_time_get_nano(), &image->base);
         }
         mtx_lock(&chain->present_mutex);
         image->present_pending = false;
         u_cnd_monotonic_broadcast(&chain->present_cond);
         mtx_unlock(&chain->present_mutex);
         continue;
      }

      wsi_metal_attach_presented_handler(chain, image, drawable,
                                         item.present_id, item.timing_serial,
                                         item.want_pid, item.want_timing);

      if (chain->cache_mtl_buffers && !image->mtl_buffer && image->base.cpu_map) {
         image->mtl_buffer = wsi_metal_layer_create_buffer(
            chain->blit_context, image->base.cpu_map,
            chain->extent.height, image->base.row_pitches[0]);
      }

      uint64_t t_blit0 = wsi_metal_fps_log_enabled() ? os_time_get_nano() : 0;
      mtx_lock(&chain->present_mutex);
      chain->metal_blits_in_flight++;
      mtx_unlock(&chain->present_mutex);

      wsi_metal_layer_blit_and_present_ex(
         chain->blit_context, &drawable,
         image->base.cpu_map, image->mtl_buffer,
         chain->extent.width, chain->extent.height,
         image->base.row_pitches[0],
         chain->base.blit.pack_422,
         vk_format_is_srgb(chain->vk_format),
         wsi_metal_blit_completed, &image->blit_cb_ctx);

      wsi_metal_fps_log_record(chain, t_blit0);
   }

   return NULL;
}

static VkResult
wsi_metal_swapchain_queue_present(struct wsi_swapchain *wsi_chain,
                                     uint32_t image_index,
                                     uint64_t present_id,
                                     const VkPresentRegionKHR *damage)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;

   assert(image_index < chain->base.image_count);

   struct wsi_metal_image *image = &chain->images[image_index];

   bool want_pid = (present_id && wsi_chain->present_wait_enabled);
   uint64_t timing_serial = chain->timing_request.serial;
   memset(&chain->timing_request, 0, sizeof(chain->timing_request));
   bool want_timing = (wsi_chain->present_timing.active && timing_serial != 0);

   if (wsi_chain->async_present) {
      mtx_lock(&chain->present_mutex);
      while (chain->present_count >= chain->present_capacity)
         u_cnd_monotonic_wait(&chain->present_cond, &chain->present_mutex);

      image->present_pending = true;
      chain->present_queue[chain->present_tail] = (struct wsi_metal_present_item) {
         .image_index = image_index,
         .present_id = present_id,
         .timing_serial = timing_serial,
         .want_pid = want_pid,
         .want_timing = want_timing,
      };
      chain->present_tail = (chain->present_tail + 1) % chain->present_capacity;
      chain->present_count++;
      u_cnd_monotonic_broadcast(&chain->present_cond);
      mtx_unlock(&chain->present_mutex);

      uint32_t width = 0u, height = 0u;
      wsi_metal_layer_size(chain->surface->pLayer, &width, &height);
      bool is_optimal = (width == chain->extent.width && height == chain->extent.height);
      return is_optimal ? VK_SUCCESS : VK_SUBOPTIMAL_KHR;
   }

   wsi_metal_attach_presented_handler(chain, image, image->drawable,
                                      present_id, timing_serial,
                                      want_pid, want_timing);

   uint64_t t_blit0 = wsi_metal_fps_log_enabled() ? os_time_get_nano() : 0;

   if (wsi_chain->wsi->sw) {
      wsi_metal_dump_frame_if_requested(chain, image);
      if (chain->cache_mtl_buffers && !image->mtl_buffer && image->base.cpu_map) {
         image->mtl_buffer = wsi_metal_layer_create_buffer(
            chain->blit_context, image->base.cpu_map,
            chain->extent.height, image->base.row_pitches[0]);
      }
      wsi_metal_layer_blit_and_present_ex(chain->blit_context,
         &image->drawable,
         image->base.cpu_map,
         image->mtl_buffer,
         chain->extent.width, chain->extent.height,
         image->base.row_pitches[0],
         chain->base.blit.pack_422,
         vk_format_is_srgb(chain->vk_format),
         NULL, NULL);
   } else {
      /* Blit is already recorded, just present now */
      wsi_metal_layer_present(&image->drawable);
   }

   wsi_metal_fps_log_record(chain, t_blit0);

   uint32_t width = 0u, height = 0u;
   wsi_metal_layer_size(chain->surface->pLayer, &width, &height);
   bool is_optimal = (width == chain->extent.width && height == chain->extent.height);
   return is_optimal ? VK_SUCCESS : VK_SUBOPTIMAL_KHR;
}

static VkResult
wsi_metal_swapchain_wait_for_present(struct wsi_swapchain *wsi_chain,
                                     uint64_t waitValue,
                                     uint64_t timeout)
{
   struct wsi_metal_swapchain *chain = (struct wsi_metal_swapchain *)wsi_chain;
   struct wsi_metal_present_info *present_info = chain->present_info;

   struct timespec abs_timespec;
   uint64_t abs_timeout = 0;

   if (timeout != 0)
      abs_timeout = os_time_get_absolute_timeout(timeout);

   /* Need to observe that the swapchain semaphore has been unsignalled,
    * as this is guaranteed when a present is complete. */
   VkResult result = wsi_swapchain_wait_for_present_semaphore(
      &chain->base, waitValue, timeout);
   if (result != VK_SUCCESS)
      return result;

   timespec_from_nsec(&abs_timespec, abs_timeout);

   mtx_lock(&present_info->mutex);
   while (present_info->present_id < waitValue) {
      int ret = u_cnd_monotonic_timedwait(&present_info->present_id_cond,
                                          &present_info->mutex,
                                          &abs_timespec);
      if (ret == thrd_timedout) {
         result = VK_TIMEOUT;
         break;
      }
      if (ret != thrd_success) {
         result = VK_ERROR_DEVICE_LOST;
         break;
      }
   }

   mtx_unlock(&present_info->mutex);
   return result;
}

static void
wsi_metal_swapchain_set_hdr_metadata(struct wsi_swapchain *wsi_chain,
                                     const VkHdrMetadataEXT* pMetadata)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;
   wsi_metal_layer_set_hdr_metadata(chain->surface->pLayer, pMetadata);
}

static void
wsi_metal_destroy_image(const struct wsi_metal_swapchain *metal_chain,
                        struct wsi_metal_image *metal_image)
{
   const struct wsi_swapchain *chain = &metal_chain->base;
   const struct wsi_device *wsi = chain->wsi;
   struct wsi_image *image = &metal_image->base;

   /* Software backends can just call common and return */
   if (wsi->sw) {
      wsi_destroy_image(chain, image);
      return;
   }

   /* Required since we allocate 2 per queue, stored with the following layout:
    * cmd_pool 0: 0, queue_count
    * cmd_pool 1: 1, 1 + queue_count
    * ...
    */
   if (image->blit.cmd_buffers) {
      int queue_count =
         chain->blit.queue != NULL ? 1 : wsi->queue_family_count;

      for (uint32_t i = 0; i < queue_count; i++) {
         if (!chain->cmd_pools[i])
            continue;
         wsi->FreeCommandBuffers(chain->device, chain->cmd_pools[i],
                                 1, &image->blit.cmd_buffers[i]);
         wsi->FreeCommandBuffers(chain->device, chain->cmd_pools[i],
                                 1, &image->blit.cmd_buffers[i + queue_count]);
      }
      vk_free(&chain->alloc, image->blit.cmd_buffers);
      image->blit.cmd_buffers = NULL;
   }

   wsi_destroy_image(chain, image);
}

static VkResult
wsi_metal_create_image(const struct wsi_metal_swapchain *metal_chain,
                       const struct wsi_image_info *info,
                       struct wsi_metal_image *metal_image)
{
   const struct wsi_swapchain *chain = &metal_chain->base;
   const struct wsi_device *wsi = chain->wsi;
   struct wsi_image *image = &metal_image->base;

   VkResult result = wsi_create_image(chain, info, image);

   /* Software backends can just call common and return */
   if (wsi->sw || result != VK_SUCCESS)
      return result;

   /* We perform blit through rendering */
   VkImageCreateInfo blit_create = chain->image_info.create;
   blit_create.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

   result = wsi->CreateImage(chain->device, &blit_create,
                             &chain->alloc, &image->blit.image);
   if (result != VK_SUCCESS)
      wsi_metal_destroy_image(metal_chain, metal_image);

   return result;
}

static VkResult
wsi_metal_swapchain_destroy(struct wsi_swapchain *wsi_chain,
                               const VkAllocationCallbacks *pAllocator)
{
   struct wsi_metal_swapchain *chain =
      (struct wsi_metal_swapchain *)wsi_chain;

   if (chain->present_thread_started) {
      mtx_lock(&chain->present_mutex);
      chain->present_stop = true;
      u_cnd_monotonic_broadcast(&chain->present_cond);
      mtx_unlock(&chain->present_mutex);
      pthread_join(chain->present_thread, NULL);
      chain->present_thread_started = false;
   }

   if (chain->present_sync_init) {
      mtx_lock(&chain->present_mutex);
      while (chain->metal_blits_in_flight > 0)
         u_cnd_monotonic_wait(&chain->present_cond, &chain->present_mutex);
      mtx_unlock(&chain->present_mutex);

      u_cnd_monotonic_destroy(&chain->present_cond);
      mtx_destroy(&chain->present_mutex);
      chain->present_sync_init = false;
   }

   if (chain->present_queue) {
      free(chain->present_queue);
      chain->present_queue = NULL;
   }

   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      struct wsi_metal_image *image = &chain->images[i];
      if (image->mtl_buffer) {
         wsi_metal_layer_destroy_buffer(image->mtl_buffer);
         image->mtl_buffer = NULL;
      }
      if (image->drawable) {
         wsi_metal_release_drawable(image->drawable);
         image->drawable = NULL;
      }

      if (image != VK_NULL_HANDLE)
         wsi_metal_destroy_image(chain, image);
   }

   if (chain->base.wsi->sw)
      wsi_destroy_metal_layer_blit_context(chain->blit_context);

   if (chain->present_info) {
      mtx_lock(&chain->present_info->mutex);
      chain->present_info->chain = NULL;
      mtx_unlock(&chain->present_info->mutex);
      wsi_metal_release_present_info(chain->present_info);
      chain->present_info = NULL;
   }

   if (chain->base.wsi->metal.get_mtl4_command_queue) {
      void *mtl4_queue = chain->base.wsi->metal.get_mtl4_command_queue(chain->base.device);
      if (mtl4_queue)
         wsi_metal_layer_remove_queue_resident(chain->surface->pLayer, mtl4_queue);
   }

   wsi_swapchain_finish(&chain->base);

   vk_free(pAllocator, chain);

   return VK_SUCCESS;
}

static VkResult
wsi_metal_surface_create_swapchain(VkIcdSurfaceBase *icd_surface,
                                      VkDevice device,
                                      struct wsi_device *wsi_device,
                                      const VkSwapchainCreateInfoKHR* pCreateInfo,
                                      const VkAllocationCallbacks* pAllocator,
                                      struct wsi_swapchain **swapchain_out)
{
   VkIcdSurfaceMetal *metal_surface = (VkIcdSurfaceMetal *)icd_surface;
   assert(metal_surface->pLayer);

   assert(pCreateInfo->sType == VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR);

   const int num_images = pCreateInfo->minImageCount;
   const bool opaque_composition =
      pCreateInfo->compositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
   const bool immediate_mode =
      pCreateInfo->presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR ||
      pCreateInfo->presentMode == VK_PRESENT_MODE_MAILBOX_KHR;

   /* Non-software implementations need to work around a Metal bug
    * when presenting through Metal4. This is accomplished through
    * setting the layer's opaque value to false. And since we will
    * be blitting to the drawable, which means rendering, we can
    * set the framebuffer only usage.
    */
   const bool layer_opaque = opaque_composition && wsi_device->sw;
   const bool framebuffer_only = !wsi_device->sw;

   VkResult result = wsi_metal_layer_configure(metal_surface->pLayer,
      pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
      num_images, pCreateInfo->imageFormat, pCreateInfo->imageColorSpace,
      layer_opaque, immediate_mode, framebuffer_only);
   if (result != VK_SUCCESS)
      return result;

   struct wsi_metal_swapchain *chain;
   size_t size = sizeof(*chain) + num_images * sizeof(chain->images[0]);
   chain = vk_zalloc(pAllocator, size, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (chain == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   /* Software drivers cannot render to an MTLTexture as of now. Rendering to
    * MTLTexture could be supported, but outside of the scope of adding a
    * Metal backend that uses MTLTexture as render target. The software path
    * will render to a CPU texture, and blit it to the presentation MTLTexture
    * at the last moment. */
   const bool is_sw_driver = wsi_device->sw;
   struct wsi_cpu_image_params cpu_params = {
      .base.image_type = WSI_IMAGE_TYPE_CPU,
   };
   struct wsi_base_image_params metal_params = {
      .image_type = WSI_IMAGE_TYPE_METAL,
   };
   struct wsi_base_image_params *params = is_sw_driver ? &cpu_params.base : &metal_params;

   result = wsi_swapchain_init(wsi_device, &chain->base, device,
                               pCreateInfo, params, pAllocator);
   if (result != VK_SUCCESS)
      goto fail_chain_alloc;

   chain->base.destroy = wsi_metal_swapchain_destroy;
   chain->base.get_wsi_image = wsi_metal_swapchain_get_wsi_image;
   chain->base.acquire_next_image = wsi_metal_swapchain_acquire_next_image;
   chain->base.release_images = wsi_metal_swapchain_release_images;
   chain->base.set_present_mode = wsi_metal_swapchain_set_present_mode;
   chain->base.queue_present = wsi_metal_swapchain_queue_present;
   chain->base.wait_for_present = wsi_metal_swapchain_wait_for_present;
   chain->base.wait_for_present2 = wsi_metal_swapchain_wait_for_present;
   chain->base.set_hdr_metadata = wsi_metal_swapchain_set_hdr_metadata;
   chain->base.set_timing_request = wsi_metal_set_timing_request;
   chain->base.poll_timing_request = wsi_metal_poll_timing_request;
   chain->base.poll_early_refresh = wsi_metal_poll_early_refresh;
   chain->base.present_timing.time_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
   chain->base.present_mode = wsi_swapchain_get_present_mode(wsi_device, pCreateInfo);
   chain->base.image_count = num_images;
   chain->extent = pCreateInfo->imageExtent;
   chain->vk_format = pCreateInfo->imageFormat;
   chain->surface = metal_surface;
   if (chain->base.present_timing.active) {
      uint64_t dur = wsi_metal_layer_get_refresh_period_ns(metal_surface->pLayer);
      wsi_swapchain_present_timing_update_refresh_rate(&chain->base, dur, dur, 0);
   }
   chain->current_image_index = 0;
   chain->opaque_composition = opaque_composition;

   chain->present_info = wsi_metal_create_present_info();
   if (chain->present_info == NULL) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_present_info;
   }
   chain->present_info->chain = chain;

   if (wsi_device->metal.get_mtl4_command_queue) {
      void *mtl4_queue = wsi_device->metal.get_mtl4_command_queue(chain->base.device);
      if (mtl4_queue)
         wsi_metal_layer_make_queue_resident(metal_surface->pLayer, mtl4_queue);
   }

   uint32_t created_image_count = 0;
   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      result = wsi_metal_create_image(chain, &chain->base.image_info,
                                      &chain->images[i]);
      if (result != VK_SUCCESS)
         goto fail_init_images;

      chain->images[i].drawable = NULL;
      chain->images[i].mtl_buffer = NULL;
      chain->images[i].present_pending = false;
      chain->images[i].blit_cb_ctx.chain = chain;
      chain->images[i].blit_cb_ctx.image_index = i;
      created_image_count++;
   }

   if (is_sw_driver) {
      chain->blit_context = wsi_create_metal_layer_blit_context();

      const char *no_cache = getenv("NVK_WSI_NO_CACHED_MTLBUF");
      chain->cache_mtl_buffers = !(no_cache && atoi(no_cache) != 0);

      if (chain->cache_mtl_buffers && chain->blit_context) {
         for (uint32_t i = 0; i < chain->base.image_count; i++) {
            struct wsi_metal_image *image = &chain->images[i];
            if (image->base.cpu_map) {
               image->mtl_buffer = wsi_metal_layer_create_buffer(
                  chain->blit_context, image->base.cpu_map,
                  chain->extent.height, image->base.row_pitches[0]);
            }
         }
      }

      const char *sync_env = getenv("NVK_WSI_SYNC_PRESENT");
      bool want_async = !(sync_env && atoi(sync_env) != 0);
      if (want_async && chain->base.image_count >= 2) {
         uint32_t cap = chain->base.image_count * 2u;
         if (cap < 16u)
            cap = 16u;
         chain->present_queue = calloc(cap, sizeof(*chain->present_queue));
         if (chain->present_queue &&
             mtx_init(&chain->present_mutex, mtx_plain) == thrd_success) {
            if (u_cnd_monotonic_init(&chain->present_cond) == thrd_success) {
               chain->present_sync_init = true;
               chain->present_capacity = cap;
               if (pthread_create(&chain->present_thread, NULL,
                                  wsi_metal_present_thread_main, chain) == 0) {
                  chain->present_thread_started = true;
                  chain->base.async_present = true;
               } else {
                  u_cnd_monotonic_destroy(&chain->present_cond);
                  mtx_destroy(&chain->present_mutex);
                  chain->present_sync_init = false;
                  free(chain->present_queue);
                  chain->present_queue = NULL;
               }
            } else {
               mtx_destroy(&chain->present_mutex);
               free(chain->present_queue);
               chain->present_queue = NULL;
            }
         } else {
            free(chain->present_queue);
            chain->present_queue = NULL;
         }
      }
   }

   *swapchain_out = &chain->base;

   return VK_SUCCESS;

fail_init_images:
   for (uint32_t i = 0; i < created_image_count; i++)
      wsi_metal_destroy_image(chain, &chain->images[i]);

   wsi_metal_release_present_info(chain->present_info);

fail_present_info:
   wsi_swapchain_finish(&chain->base);

fail_chain_alloc:
   vk_free(pAllocator, chain);

   return result;
}

VkResult
wsi_metal_init_wsi(struct wsi_device *wsi_device,
                    const VkAllocationCallbacks *alloc,
                    VkPhysicalDevice physical_device)
{
   struct wsi_metal *wsi;
   VkResult result;

   wsi = vk_alloc(alloc, sizeof(*wsi), 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!wsi) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail;
   }

   wsi->physical_device = physical_device;
   wsi->alloc = alloc;
   wsi->wsi = wsi_device;

   wsi->base.get_support = wsi_metal_surface_get_support;
   wsi->base.get_capabilities2 = wsi_metal_surface_get_capabilities2;
   wsi->base.get_formats = wsi_metal_surface_get_formats;
   wsi->base.get_formats2 = wsi_metal_surface_get_formats2;
   wsi->base.get_present_modes = wsi_metal_surface_get_present_modes;
   wsi->base.get_present_rectangles = wsi_metal_surface_get_present_rectangles;
   wsi->base.create_swapchain = wsi_metal_surface_create_swapchain;

   wsi_device->wsi[VK_ICD_WSI_PLATFORM_METAL] = &wsi->base;

   return VK_SUCCESS;

fail:
   wsi_device->wsi[VK_ICD_WSI_PLATFORM_METAL] = NULL;

   return result;
}

void
wsi_metal_finish_wsi(struct wsi_device *wsi_device,
                    const VkAllocationCallbacks *alloc)
{
   struct wsi_metal *wsi =
      (struct wsi_metal *)wsi_device->wsi[VK_ICD_WSI_PLATFORM_METAL];
   if (!wsi)
      return;

   vk_free(alloc, wsi);
}

VKAPI_ATTR VkResult VKAPI_CALL
wsi_CreateMetalSurfaceEXT(
   VkInstance _instance,
   const VkMetalSurfaceCreateInfoEXT* pCreateInfo,
   const VkAllocationCallbacks* pAllocator,
   VkSurfaceKHR* pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   VkIcdSurfaceMetal *surface;

   surface = vk_alloc2(&instance->alloc, pAllocator, sizeof *surface, 8,
                       VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (surface == NULL)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   surface->base.platform = VK_ICD_WSI_PLATFORM_METAL;
   surface->pLayer = pCreateInfo->pLayer;
   assert(surface->pLayer);

   *pSurface = VkIcdSurfaceBase_to_handle(&surface->base);
   return VK_SUCCESS;
}

static VkResult
wsi_metal_create_mem(const struct wsi_swapchain *chain,
                     const struct wsi_image_info *info,
                     struct wsi_image *image)
{
   assert(chain->blit.type == WSI_SWAPCHAIN_IMAGE_BLIT);

   const struct wsi_device *wsi = chain->wsi;

   VkMemoryRequirements requirements;
   wsi->GetImageMemoryRequirements(chain->device, image->image, &requirements);

   struct wsi_memory_allocate_info memory_wsi_info = {
      .sType = VK_STRUCTURE_TYPE_WSI_MEMORY_ALLOCATE_INFO_MESA,
      .pNext = NULL,
      .implicit_sync = false,
   };
   VkMemoryDedicatedAllocateInfo image_mem_dedicated_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .pNext = &memory_wsi_info,
      .image = image->image,
      .buffer = VK_NULL_HANDLE,
   };
   VkMemoryAllocateInfo image_mem_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &image_mem_dedicated_info,
      .allocationSize = requirements.size,
      .memoryTypeIndex = wsi_select_device_memory_type(wsi, requirements.memoryTypeBits),
   };

   return wsi->AllocateMemory(chain->device, &image_mem_info,
                              &chain->alloc, &image->memory);
}

static VkResult
wsi_metal_allocate_command_buffer(const struct wsi_swapchain *chain,
                                  const struct wsi_image_info *info,
                                  struct wsi_image *image)
{
   const struct wsi_device *wsi = chain->wsi;
   /* We need to create 2 command buffers per queue to be able to ping pong the blit.
    * The first queue_family_count will store the next blit command,
    * and the remaining will store the ones in flight. */
   int cmd_buffer_count =
      chain->blit.queue != NULL ? 2 : wsi->queue_family_count * 2;
   image->blit.cmd_buffers =
      vk_zalloc(&chain->alloc,
                sizeof(VkCommandBuffer) * cmd_buffer_count, 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);

   return image->blit.cmd_buffers ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}

/* Common utilities required by wsi_common.c */
VkResult
wsi_metal_configure_image(const struct wsi_swapchain *chain,
                          const VkSwapchainCreateInfoKHR *pCreateInfo,
                          const struct wsi_metal_image_params *params,
                          struct wsi_image_info *info)
{
   VkResult result =
      wsi_configure_image(chain, pCreateInfo, 0, info);
   if (result != VK_SUCCESS)
      return result;

   if (chain->blit.type != WSI_SWAPCHAIN_NO_BLIT) {
      info->create.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
      info->usage2.usage |= VK_IMAGE_USAGE_2_TRANSFER_SRC_BIT_KHR;
      info->wsi.blit_src = true;
      info->finish_create = wsi_metal_allocate_command_buffer;
      info->select_image_memory_type = wsi_select_device_memory_type;
      info->create_mem = wsi_metal_create_mem;
   }

   return VK_SUCCESS;
}
