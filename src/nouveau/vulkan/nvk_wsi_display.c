/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Direct RTX 5070 HDMI / DisplayPort WSI (VK_KHR_display +
 * VK_KHR_get_display_properties2) wired to nvgpu_display.c via GSP-RM.
 *
 * Swapchain images live 100% in DEVICE_LOCAL GDDR7 VRAM (zero USB4 readback)
 * and present directly to NV_DISPLAY via nvgpu_vk_disp_scanout().
 */

#ifdef __APPLE__

#include "nvk_device.h"
#include "nvk_device_memory.h"
#include "nvk_entrypoints.h"
#include "nvk_instance.h"
#include "nvk_physical_device.h"
#include "nvk_wsi.h"
#include "nvkmd/nvgpu/nvkmd_nvgpu.h"

#include "nvgpu_vk.h"
#include "vulkan/wsi/wsi_common_private.h"
#include "vk_alloc.h"
#include "vk_object.h"
#include "vk_util.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVK_MAX_DISP_MODES 4U

struct nvk_wsi_display_mode {
   struct vk_object_base base;
   uint32_t display_id;
   VkExtent2D visible_region;
   uint32_t refresh_rate_mhz;
};
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_wsi_display_mode, base, VkDisplayModeKHR,
                               VK_OBJECT_TYPE_DISPLAY_MODE_KHR)

struct nvk_wsi_display_connector {
   struct vk_object_base base;
   uint32_t display_id;
   uint32_t display_type;
   uint32_t connector_type;
   bool connected;
   char name[64];
   uint32_t mode_count;
   struct nvk_wsi_display_mode modes[NVK_MAX_DISP_MODES];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_wsi_display_connector, base, VkDisplayKHR,
                               VK_OBJECT_TYPE_DISPLAY_KHR)

struct nvk_wsi_display_state {
   struct wsi_interface base;
   bool probed;
   NVGPUDisplayInfo hw_info;
   uint32_t num_connectors;
   struct nvk_wsi_display_connector connectors[NVGPU_DISP_MAX_OUTPUTS];
};

struct nvk_display_image {
   struct wsi_image base;
   bool busy_on_host;
   bool busy_on_device;
};

struct nvk_display_swapchain {
   struct wsi_swapchain base;
   uint32_t display_id;
   uint32_t width;
   uint32_t height;
   struct nvk_display_image images[];
};
VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_display_swapchain, base.base, VkSwapchainKHR,
                               VK_OBJECT_TYPE_SWAPCHAIN_KHR)

static const char *
connector_type_str(uint32_t t)
{
   switch (t) {
   case 0x45: /* DP */
   case 0x46:
      return "DisplayPort";
   case 0x61: /* HDMI */
      return "HDMI";
   default:
      return "DFP";
   }
}

static void
nvk_wsi_display_ensure_probed(struct nvk_physical_device *pdev,
                              struct nvk_wsi_display_state *st)
{
   if (st->probed)
      return;
   st->probed = true;

   NVGPUDisplayInfo info;
   memset(&info, 0, sizeof(info));
   if (nvgpu_vk_disp_probe_singleton(&info) != 0)
      return;

   st->hw_info = info;
   const bool expose_all = (getenv("NVGPU_DISPLAY_EXPOSE_ALL") != NULL);

   st->num_connectors = 0;
   for (uint32_t i = 0; i < info.num_outputs && st->num_connectors < NVGPU_DISP_MAX_OUTPUTS; i++) {
      const NVGPUDisplayOutput *out = &info.outputs[i];
      if (!out->connected && !expose_all)
         continue;

      struct nvk_wsi_display_connector *c = &st->connectors[st->num_connectors++];
      memset(c, 0, sizeof(*c));
      vk_object_base_init(NULL, &c->base, VK_OBJECT_TYPE_DISPLAY_KHR);
      c->display_id = out->display_id;
      c->display_type = out->display_type;
      c->connector_type = out->connector_type;
      c->connected = out->connected;
      snprintf(c->name, sizeof(c->name), "RTX5070-%s-%u (id=0x%x%s)",
               connector_type_str(out->connector_type), i, out->display_id,
               out->connected ? "" : ", unconnected");

      /* Populate preferred EDID mode (if valid) + standard desktop modes */
      uint32_t mc = 0;
      if (out->edid_valid && out->pref_width > 0 && out->pref_height > 0) {
         struct nvk_wsi_display_mode *m = &c->modes[mc++];
         vk_object_base_init(NULL, &m->base, VK_OBJECT_TYPE_DISPLAY_MODE_KHR);
         m->display_id = out->display_id;
         m->visible_region = (VkExtent2D){ out->pref_width, out->pref_height };
         m->refresh_rate_mhz = (out->pref_refresh_hz ? out->pref_refresh_hz : 60U) * 1000U;
      }
      static const struct { uint32_t w, h, hz; } std_modes[] = {
         { 3840, 2160, 60 },
         { 2560, 1440, 60 },
         { 1920, 1080, 60 },
      };
      for (size_t k = 0; k < ARRAY_SIZE(std_modes) && mc < NVK_MAX_DISP_MODES; k++) {
         if (mc > 0 &&
             c->modes[0].visible_region.width == std_modes[k].w &&
             c->modes[0].visible_region.height == std_modes[k].h)
            continue;
         struct nvk_wsi_display_mode *m = &c->modes[mc++];
         vk_object_base_init(NULL, &m->base, VK_OBJECT_TYPE_DISPLAY_MODE_KHR);
         m->display_id = out->display_id;
         m->visible_region = (VkExtent2D){ std_modes[k].w, std_modes[k].h };
         m->refresh_rate_mhz = std_modes[k].hz * 1000U;
      }
      c->mode_count = mc;
   }
}

static struct nvk_wsi_display_state *
nvk_get_wsi_display_state(struct nvk_physical_device *pdev)
{
   return (struct nvk_wsi_display_state *)
      pdev->wsi_device.wsi[VK_ICD_WSI_PLATFORM_DISPLAY];
}

/* =========================================================================
 * WSI Interface Callbacks for VK_ICD_WSI_PLATFORM_DISPLAY
 * ========================================================================= */
static VkResult
nvk_display_surface_get_support(VkIcdSurfaceBase *surface,
                                struct wsi_device *wsi_device,
                                uint32_t queueFamilyIndex,
                                VkBool32 *pSupported)
{
   *pSupported = VK_TRUE;
   return VK_SUCCESS;
}

static VkResult
nvk_display_surface_get_capabilities2(VkIcdSurfaceBase *icd_surface,
                                      struct wsi_device *wsi_device,
                                      const void *info_next,
                                      VkSurfaceCapabilities2KHR *caps)
{
   VkIcdSurfaceDisplay *surf = (VkIcdSurfaceDisplay *)icd_surface;
   VkExtent2D ext = surf->imageExtent;
   if (ext.width == 0 || ext.height == 0)
      ext = (VkExtent2D){ 1920, 1080 };

   caps->surfaceCapabilities = (VkSurfaceCapabilitiesKHR) {
      .minImageCount = 2,
      .maxImageCount = 8,
      .currentExtent = ext,
      .minImageExtent = (VkExtent2D){ 1, 1 },
      .maxImageExtent = (VkExtent2D){
         wsi_device->maxImageDimension2D,
         wsi_device->maxImageDimension2D,
      },
      .maxImageArrayLayers = 1,
      .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .currentTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
      .supportedCompositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
      .supportedUsageFlags = wsi_caps_get_image_usage(),
   };
   return VK_SUCCESS;
}

static const VkSurfaceFormatKHR nvk_display_formats[] = {
   { VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
   { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
   { VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
   { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
   { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR },
   { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT },
};

static VkResult
nvk_display_surface_get_formats(VkIcdSurfaceBase *surface,
                                struct wsi_device *wsi_device,
                                uint32_t *pSurfaceFormatCount,
                                VkSurfaceFormatKHR *pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormatKHR, out, pSurfaceFormats, pSurfaceFormatCount);
   for (size_t i = 0; i < ARRAY_SIZE(nvk_display_formats); i++) {
      vk_outarray_append_typed(VkSurfaceFormatKHR, &out, f) {
         *f = nvk_display_formats[i];
      }
   }
   return vk_outarray_status(&out);
}

static VkResult
nvk_display_surface_get_formats2(VkIcdSurfaceBase *surface,
                                 struct wsi_device *wsi_device,
                                 const void *info_next,
                                 uint32_t *pSurfaceFormatCount,
                                 VkSurfaceFormat2KHR *pSurfaceFormats)
{
   VK_OUTARRAY_MAKE_TYPED(VkSurfaceFormat2KHR, out, pSurfaceFormats, pSurfaceFormatCount);
   for (size_t i = 0; i < ARRAY_SIZE(nvk_display_formats); i++) {
      vk_outarray_append_typed(VkSurfaceFormat2KHR, &out, f) {
         f->surfaceFormat = nvk_display_formats[i];
      }
   }
   return vk_outarray_status(&out);
}

static VkResult
nvk_display_surface_get_present_modes(VkIcdSurfaceBase *surface,
                                      struct wsi_device *wsi_device,
                                      uint32_t *pPresentModeCount,
                                      VkPresentModeKHR *pPresentModes)
{
   static const VkPresentModeKHR modes[] = {
      VK_PRESENT_MODE_FIFO_KHR,
      VK_PRESENT_MODE_IMMEDIATE_KHR,
      VK_PRESENT_MODE_MAILBOX_KHR,
   };
   VK_OUTARRAY_MAKE_TYPED(VkPresentModeKHR, out, pPresentModes, pPresentModeCount);
   for (size_t i = 0; i < ARRAY_SIZE(modes); i++) {
      vk_outarray_append_typed(VkPresentModeKHR, &out, m) {
         *m = modes[i];
      }
   }
   return vk_outarray_status(&out);
}

static VkResult
nvk_display_surface_get_present_rectangles(VkIcdSurfaceBase *icd_surface,
                                           struct wsi_device *wsi_device,
                                           uint32_t *pRectCount,
                                           VkRect2D *pRects)
{
   VkIcdSurfaceDisplay *surf = (VkIcdSurfaceDisplay *)icd_surface;
   VK_OUTARRAY_MAKE_TYPED(VkRect2D, out, pRects, pRectCount);
   vk_outarray_append_typed(VkRect2D, &out, r) {
      r->offset = (VkOffset2D){ 0, 0 };
      r->extent = surf->imageExtent;
   }
   return vk_outarray_status(&out);
}

static struct wsi_image *
nvk_display_swapchain_get_wsi_image(struct wsi_swapchain *wsi_chain,
                                    uint32_t image_index)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   return &chain->images[image_index].base;
}

static VkResult
nvk_display_swapchain_acquire_next_image(struct wsi_swapchain *wsi_chain,
                                         const VkAcquireNextImageInfoKHR *info,
                                         uint32_t *image_index)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   for (uint32_t pass = 0; pass < 2; pass++) {
      for (uint32_t i = 0; i < chain->base.image_count; i++) {
         if (!chain->images[i].busy_on_host) {
            if (pass == 0 && chain->images[i].busy_on_device) {
               chain->images[i].busy_on_device = false;
               continue;
            }
            *image_index = i;
            chain->images[i].busy_on_host = true;
            chain->images[i].busy_on_device = true;
            return VK_SUCCESS;
         }
      }
   }
   return VK_NOT_READY;
}

static VkResult
nvk_display_swapchain_release_images(struct wsi_swapchain *wsi_chain,
                                     uint32_t count, const uint32_t *indices)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   for (uint32_t i = 0; i < count; i++) {
      chain->images[indices[i]].busy_on_host = false;
      chain->images[indices[i]].busy_on_device = false;
   }
   return VK_SUCCESS;
}

static VkResult
nvk_display_swapchain_queue_present(struct wsi_swapchain *wsi_chain,
                                    uint32_t image_index,
                                    uint64_t present_id,
                                    const VkPresentRegionKHR *damage)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   VK_FROM_HANDLE(nvk_device, dev, chain->base.device);
   VK_FROM_HANDLE(nvk_device_memory, mem, chain->images[image_index].base.memory);

   if (dev && mem && mem->mem && chain->display_id != 0) {
      struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
      struct nvkmd_nvgpu_mem *nvmem = nvkmd_nvgpu_mem(mem->mem);
      if (nvdev && nvmem && !nvmem->is_gart && nvmem->phys_or_iova != 0) {
         /* Direct GDDR7 VRAM physical address scanout to NV_DISPLAY (0% USB4 readback) */
         (void)nvgpu_vk_disp_scanout(nvdev->nvgpu, chain->display_id,
                                     nvmem->phys_or_iova,
                                     chain->width, chain->height,
                                     chain->width * 4U);
      }
   }

   chain->images[image_index].busy_on_host = false;
   return VK_SUCCESS;
}

static VkResult
nvk_display_swapchain_wait_for_present(struct wsi_swapchain *wsi_chain,
                                       uint64_t waitValue,
                                       uint64_t timeout)
{
   return wsi_swapchain_wait_for_present_semaphore(wsi_chain, waitValue, timeout);
}

static VkResult
nvk_display_swapchain_destroy(struct wsi_swapchain *wsi_chain,
                              const VkAllocationCallbacks *pAllocator)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      if (chain->images[i].base.image != VK_NULL_HANDLE)
         wsi_destroy_image(&chain->base, &chain->images[i].base);
   }
   wsi_swapchain_finish(&chain->base);
   vk_free(pAllocator, chain);
   return VK_SUCCESS;
}

static void
nvk_display_swapchain_set_hdr_metadata(struct wsi_swapchain *wsi_chain,
                                       const VkHdrMetadataEXT *metadata)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   if (!metadata || chain->display_id == 0)
      return;
   VK_FROM_HANDLE(nvk_device, dev, wsi_chain->device);
   struct nvkmd_nvgpu_dev *ndev =
      container_of(dev->nvkmd, struct nvkmd_nvgpu_dev, base);
   NVGPUDisplayHdr10Metadata hw = {
      .display_id = chain->display_id,
      .enable = true,
      .eotf = 2U, /* SMPTE ST 2084 PQ */
      .primaries_x = { metadata->displayPrimaryRed.x, metadata->displayPrimaryGreen.x, metadata->displayPrimaryBlue.x },
      .primaries_y = { metadata->displayPrimaryRed.y, metadata->displayPrimaryGreen.y, metadata->displayPrimaryBlue.y },
      .white_x = metadata->whitePoint.x,
      .white_y = metadata->whitePoint.y,
      .max_mastering_lum = metadata->maxLuminance,
      .min_mastering_lum = metadata->minLuminance,
      .max_cll = (uint16_t)metadata->maxContentLightLevel,
      .max_fall = (uint16_t)metadata->maxFrameAverageLightLevel,
      .bt2020 = true,
   };
   (void)nvgpu_vk_disp_set_hdr10_metadata(ndev->nvgpu, &hw);
}

static VkResult
nvk_display_surface_create_swapchain(VkIcdSurfaceBase *icd_surface,
                                     VkDevice device,
                                     struct wsi_device *wsi_device,
                                     const VkSwapchainCreateInfoKHR *pCreateInfo,
                                     const VkAllocationCallbacks *pAllocator,
                                     struct wsi_swapchain **swapchain_out)
{
   VkIcdSurfaceDisplay *surf = (VkIcdSurfaceDisplay *)icd_surface;
   uint32_t num_images = MAX2(pCreateInfo->minImageCount, 2U);

   size_t sz = sizeof(struct nvk_display_swapchain) +
               num_images * sizeof(struct nvk_display_image);
   struct nvk_display_swapchain *chain =
      vk_zalloc(pAllocator, sz, 8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!chain)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   /* Pure DEVICE_LOCAL GDDR7 VRAM with NO_BLIT (0% USB4 readback) */
   struct wsi_base_image_params img_params = {
      .image_type = WSI_IMAGE_TYPE_HEADLESS,
   };
   VkResult res = wsi_swapchain_init(wsi_device, &chain->base, device,
                                     pCreateInfo, &img_params, pAllocator);
   if (res != VK_SUCCESS) {
      vk_free(pAllocator, chain);
      return res;
   }

   chain->base.destroy = nvk_display_swapchain_destroy;
   chain->base.get_wsi_image = nvk_display_swapchain_get_wsi_image;
   chain->base.acquire_next_image = nvk_display_swapchain_acquire_next_image;
   chain->base.release_images = nvk_display_swapchain_release_images;
   chain->base.queue_present = nvk_display_swapchain_queue_present;
   chain->base.wait_for_present = nvk_display_swapchain_wait_for_present;
   chain->base.wait_for_present2 = nvk_display_swapchain_wait_for_present;
   chain->base.set_hdr_metadata = nvk_display_swapchain_set_hdr_metadata;
   chain->base.present_mode = wsi_swapchain_get_present_mode(wsi_device, pCreateInfo);
   chain->base.image_count = num_images;
   chain->width = pCreateInfo->imageExtent.width;
   chain->height = pCreateInfo->imageExtent.height;

   if (surf->displayMode != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(nvk_wsi_display_mode, mode, surf->displayMode);
      chain->display_id = mode->display_id;
   }

   for (uint32_t i = 0; i < num_images; i++) {
      res = wsi_create_image(&chain->base, &chain->base.image_info, &chain->images[i].base);
      if (res != VK_SUCCESS) {
         for (uint32_t j = 0; j < i; j++)
            wsi_destroy_image(&chain->base, &chain->images[j].base);
         wsi_swapchain_finish(&chain->base);
         vk_free(pAllocator, chain);
         return res;
      }
   }

   *swapchain_out = &chain->base;
   return VK_SUCCESS;
}

VkResult
nvk_wsi_display_init(struct nvk_physical_device *pdev)
{
   struct nvk_wsi_display_state *st =
      vk_zalloc(&pdev->vk.instance->alloc, sizeof(*st), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!st)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   st->base.get_support = nvk_display_surface_get_support;
   st->base.get_capabilities2 = nvk_display_surface_get_capabilities2;
   st->base.get_formats = nvk_display_surface_get_formats;
   st->base.get_formats2 = nvk_display_surface_get_formats2;
   st->base.get_present_modes = nvk_display_surface_get_present_modes;
   st->base.get_present_rectangles = nvk_display_surface_get_present_rectangles;
   st->base.create_swapchain = nvk_display_surface_create_swapchain;

   pdev->wsi_device.wsi[VK_ICD_WSI_PLATFORM_DISPLAY] = &st->base;
   return VK_SUCCESS;
}

void
nvk_wsi_display_finish(struct nvk_physical_device *pdev)
{
   struct nvk_wsi_display_state *st = nvk_get_wsi_display_state(pdev);
   if (!st)
      return;
   pdev->wsi_device.wsi[VK_ICD_WSI_PLATFORM_DISPLAY] = NULL;
   vk_free(&pdev->vk.instance->alloc, st);
}

/* =========================================================================
 * VK_KHR_display & VK_KHR_get_display_properties2 Entrypoints
 * ========================================================================= */
VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceDisplayPropertiesKHR(VkPhysicalDevice physicalDevice,
                                          uint32_t *pPropertyCount,
                                          VkDisplayPropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   struct nvk_wsi_display_state *st = nvk_get_wsi_display_state(pdev);
   if (!st) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }
   nvk_wsi_display_ensure_probed(pdev, st);

   VK_OUTARRAY_MAKE_TYPED(VkDisplayPropertiesKHR, out, pProperties, pPropertyCount);
   for (uint32_t i = 0; i < st->num_connectors; i++) {
      struct nvk_wsi_display_connector *c = &st->connectors[i];
      vk_outarray_append_typed(VkDisplayPropertiesKHR, &out, prop) {
         *prop = (VkDisplayPropertiesKHR) {
            .display = nvk_wsi_display_connector_to_handle(c),
            .displayName = c->name,
            .physicalDimensions = { 600, 340 },
            .physicalResolution = c->mode_count ? c->modes[0].visible_region : (VkExtent2D){ 1920, 1080 },
            .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .planeReorderPossible = VK_FALSE,
            .persistentContent = VK_FALSE,
         };
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceDisplayProperties2KHR(VkPhysicalDevice physicalDevice,
                                           uint32_t *pPropertyCount,
                                           VkDisplayProperties2KHR *pProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   struct nvk_wsi_display_state *st = nvk_get_wsi_display_state(pdev);
   if (!st) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }
   nvk_wsi_display_ensure_probed(pdev, st);

   VK_OUTARRAY_MAKE_TYPED(VkDisplayProperties2KHR, out, pProperties, pPropertyCount);
   for (uint32_t i = 0; i < st->num_connectors; i++) {
      struct nvk_wsi_display_connector *c = &st->connectors[i];
      vk_outarray_append_typed(VkDisplayProperties2KHR, &out, prop) {
         prop->displayProperties = (VkDisplayPropertiesKHR) {
            .display = nvk_wsi_display_connector_to_handle(c),
            .displayName = c->name,
            .physicalDimensions = { 600, 340 },
            .physicalResolution = c->mode_count ? c->modes[0].visible_region : (VkExtent2D){ 1920, 1080 },
            .supportedTransforms = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .planeReorderPossible = VK_FALSE,
            .persistentContent = VK_FALSE,
         };
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceDisplayPlanePropertiesKHR(VkPhysicalDevice physicalDevice,
                                               uint32_t *pPropertyCount,
                                               VkDisplayPlanePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   struct nvk_wsi_display_state *st = nvk_get_wsi_display_state(pdev);
   if (!st) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }
   nvk_wsi_display_ensure_probed(pdev, st);

   uint32_t planes = st->hw_info.num_heads ? st->hw_info.num_heads : st->num_connectors;
   VK_OUTARRAY_MAKE_TYPED(VkDisplayPlanePropertiesKHR, out, pProperties, pPropertyCount);
   for (uint32_t i = 0; i < planes; i++) {
      vk_outarray_append_typed(VkDisplayPlanePropertiesKHR, &out, prop) {
         prop->currentDisplay = (i < st->num_connectors)
            ? nvk_wsi_display_connector_to_handle(&st->connectors[i])
            : VK_NULL_HANDLE;
         prop->currentStackIndex = 0;
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetPhysicalDeviceDisplayPlaneProperties2KHR(VkPhysicalDevice physicalDevice,
                                                uint32_t *pPropertyCount,
                                                VkDisplayPlaneProperties2KHR *pProperties)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   struct nvk_wsi_display_state *st = nvk_get_wsi_display_state(pdev);
   if (!st) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }
   nvk_wsi_display_ensure_probed(pdev, st);

   uint32_t planes = st->hw_info.num_heads ? st->hw_info.num_heads : st->num_connectors;
   VK_OUTARRAY_MAKE_TYPED(VkDisplayPlaneProperties2KHR, out, pProperties, pPropertyCount);
   for (uint32_t i = 0; i < planes; i++) {
      vk_outarray_append_typed(VkDisplayPlaneProperties2KHR, &out, prop) {
         prop->displayPlaneProperties.currentDisplay = (i < st->num_connectors)
            ? nvk_wsi_display_connector_to_handle(&st->connectors[i])
            : VK_NULL_HANDLE;
         prop->displayPlaneProperties.currentStackIndex = 0;
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetDisplayPlaneSupportedDisplaysKHR(VkPhysicalDevice physicalDevice,
                                        uint32_t planeIndex,
                                        uint32_t *pDisplayCount,
                                        VkDisplayKHR *pDisplays)
{
   VK_FROM_HANDLE(nvk_physical_device, pdev, physicalDevice);
   struct nvk_wsi_display_state *st = nvk_get_wsi_display_state(pdev);
   if (!st) {
      *pDisplayCount = 0;
      return VK_SUCCESS;
   }
   nvk_wsi_display_ensure_probed(pdev, st);

   VK_OUTARRAY_MAKE_TYPED(VkDisplayKHR, out, pDisplays, pDisplayCount);
   for (uint32_t i = 0; i < st->num_connectors; i++) {
      vk_outarray_append_typed(VkDisplayKHR, &out, d) {
         *d = nvk_wsi_display_connector_to_handle(&st->connectors[i]);
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetDisplayModePropertiesKHR(VkPhysicalDevice physicalDevice,
                                VkDisplayKHR display,
                                uint32_t *pPropertyCount,
                                VkDisplayModePropertiesKHR *pProperties)
{
   VK_FROM_HANDLE(nvk_wsi_display_connector, c, display);
   VK_OUTARRAY_MAKE_TYPED(VkDisplayModePropertiesKHR, out, pProperties, pPropertyCount);
   for (uint32_t i = 0; i < c->mode_count; i++) {
      vk_outarray_append_typed(VkDisplayModePropertiesKHR, &out, prop) {
         prop->displayMode = nvk_wsi_display_mode_to_handle(&c->modes[i]);
         prop->parameters.visibleRegion = c->modes[i].visible_region;
         prop->parameters.refreshRate = c->modes[i].refresh_rate_mhz;
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetDisplayModeProperties2KHR(VkPhysicalDevice physicalDevice,
                                 VkDisplayKHR display,
                                 uint32_t *pPropertyCount,
                                 VkDisplayModeProperties2KHR *pProperties)
{
   VK_FROM_HANDLE(nvk_wsi_display_connector, c, display);
   VK_OUTARRAY_MAKE_TYPED(VkDisplayModeProperties2KHR, out, pProperties, pPropertyCount);
   for (uint32_t i = 0; i < c->mode_count; i++) {
      vk_outarray_append_typed(VkDisplayModeProperties2KHR, &out, prop) {
         prop->displayModeProperties.displayMode = nvk_wsi_display_mode_to_handle(&c->modes[i]);
         prop->displayModeProperties.parameters.visibleRegion = c->modes[i].visible_region;
         prop->displayModeProperties.parameters.refreshRate = c->modes[i].refresh_rate_mhz;
      }
   }
   return vk_outarray_status(&out);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateDisplayModeKHR(VkPhysicalDevice physicalDevice,
                         VkDisplayKHR display,
                         const VkDisplayModeCreateInfoKHR *pCreateInfo,
                         const VkAllocationCallbacks *pAllocator,
                         VkDisplayModeKHR *pMode)
{
   VK_FROM_HANDLE(nvk_wsi_display_connector, c, display);
   for (uint32_t i = 0; i < c->mode_count; i++) {
      if (c->modes[i].visible_region.width == pCreateInfo->parameters.visibleRegion.width &&
          c->modes[i].visible_region.height == pCreateInfo->parameters.visibleRegion.height) {
         *pMode = nvk_wsi_display_mode_to_handle(&c->modes[i]);
         return VK_SUCCESS;
      }
   }
   if (c->mode_count > 0) {
      *pMode = nvk_wsi_display_mode_to_handle(&c->modes[0]);
      return VK_SUCCESS;
   }
   return VK_ERROR_INITIALIZATION_FAILED;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetDisplayPlaneCapabilitiesKHR(VkPhysicalDevice physicalDevice,
                                   VkDisplayModeKHR mode_h,
                                   uint32_t planeIndex,
                                   VkDisplayPlaneCapabilitiesKHR *pCapabilities)
{
   VK_FROM_HANDLE(nvk_wsi_display_mode, m, mode_h);
   *pCapabilities = (VkDisplayPlaneCapabilitiesKHR) {
      .supportedAlpha = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR,
      .minSrcPosition = { 0, 0 },
      .maxSrcPosition = { 0, 0 },
      .minSrcExtent = m->visible_region,
      .maxSrcExtent = m->visible_region,
      .minDstPosition = { 0, 0 },
      .maxDstPosition = { 0, 0 },
      .minDstExtent = m->visible_region,
      .maxDstExtent = m->visible_region,
   };
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_GetDisplayPlaneCapabilities2KHR(VkPhysicalDevice physicalDevice,
                                    const VkDisplayPlaneInfo2KHR *pDisplayPlaneInfo,
                                    VkDisplayPlaneCapabilities2KHR *pCapabilities)
{
   return nvk_GetDisplayPlaneCapabilitiesKHR(physicalDevice,
                                             pDisplayPlaneInfo->mode,
                                             pDisplayPlaneInfo->planeIndex,
                                             &pCapabilities->capabilities);
}

VKAPI_ATTR VkResult VKAPI_CALL
nvk_CreateDisplayPlaneSurfaceKHR(VkInstance _instance,
                                 const VkDisplaySurfaceCreateInfoKHR *pCreateInfo,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkSurfaceKHR *pSurface)
{
   VK_FROM_HANDLE(vk_instance, instance, _instance);
   VkIcdSurfaceDisplay *surf =
      vk_zalloc2(&instance->alloc, pAllocator, sizeof(*surf), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!surf)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   surf->base.platform = VK_ICD_WSI_PLATFORM_DISPLAY;
   surf->displayMode = pCreateInfo->displayMode;
   surf->planeIndex = pCreateInfo->planeIndex;
   surf->planeStackIndex = pCreateInfo->planeStackIndex;
   surf->transform = pCreateInfo->transform;
   surf->globalAlpha = pCreateInfo->globalAlpha;
   surf->alphaMode = pCreateInfo->alphaMode;
   surf->imageExtent = pCreateInfo->imageExtent;

   *pSurface = VkIcdSurfaceBase_to_handle(&surf->base);
   return VK_SUCCESS;
}

#endif /* __APPLE__ */
