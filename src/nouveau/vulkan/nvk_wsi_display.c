/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 *
 * Direct RTX 5070 HDMI / DisplayPort WSI (VK_KHR_display +
 * VK_KHR_get_display_properties2) wired to nvgpu_display.c via GSP-RM.
 *
 * Uses pure DEVICE_LOCAL uncompressed GDDR7 VRAM (NIL TuringColor2D GOB
 * block-linear or pitch), zero-CPU-stall GPU render fence -> NvDisplay
 * 64-bit Acquire semaphore handoff, and 64-bit Release semaphore flip
 * fences for FIFO / MAILBOX / IMMEDIATE presentation and VRR/HDR10.
 */

#ifdef __APPLE__

#include "nvk_device.h"
#include "nvk_device_memory.h"
#include "nvk_entrypoints.h"
#include "nvk_image.h"
#include "nvk_instance.h"
#include "nvk_physical_device.h"
#include "nvk_wsi.h"
#include "nvkmd/nvgpu/nvkmd_nvgpu.h"

#include "nvgpu_vk.h"
#include "vulkan/wsi/wsi_common_private.h"
#include "vk_alloc.h"
#include "vk_fence.h"
#include "vk_object.h"
#include "vk_sync_binary.h"
#include "vk_util.h"
#include "util/simple_mtx.h"

/* MacTypes.h (pulled in via CoreFoundation/nvgpu_vk.h) defines `nil`, which
 * collides with struct nvk_image_plane::nil. */
#ifdef nil
#undef nil
#endif

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NVK_MAX_DISP_MODES NVGPU_DISP_MAX_MODES
#define NVK_DISP_PRESENT_RING_SIZE 64U

struct nvk_wsi_display_mode {
   struct vk_object_base base;
   uint32_t display_id;
   uint32_t mode_index;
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
   bool vrr_capable;
   uint32_t vrr_min_hz;
   uint32_t vrr_max_hz;
   VkExtent2D dimensions;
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
   uint64_t vram_pa;
   uint32_t stride_bytes;
   uint8_t  is_block_linear;
   uint8_t  log2_gobs_per_block_y;
   bool     acquired_by_app;
   bool     is_scanout_front;
   uint64_t release_flip_seq;
};

struct nvk_display_present_entry {
   uint64_t present_id;
   uint64_t flip_seq;
};

struct nvk_display_swapchain {
   struct wsi_swapchain base;
   uint32_t display_id;
   uint32_t mode_index;
   uint32_t hw_format;
   uint32_t width;
   uint32_t height;
   uint32_t front_image_idx;
   bool vrr_enabled;
   bool hdr_failed;
   bool skip_hw;
   simple_mtx_t present_mtx;
   uint32_t present_ring_wr;
   uint64_t latest_flip_seq;
   struct nvk_display_present_entry present_ring[NVK_DISP_PRESENT_RING_SIZE];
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

static bool
nvk_display_map_format(VkFormat vk_fmt, uint32_t *out_hw_fmt)
{
   switch (vk_fmt) {
   case VK_FORMAT_B8G8R8A8_SRGB:
   case VK_FORMAT_B8G8R8A8_UNORM:
      *out_hw_fmt = NVGPU_DISP_FMT_B8G8R8A8;
      return true;
   case VK_FORMAT_R8G8B8A8_SRGB:
   case VK_FORMAT_R8G8B8A8_UNORM:
      *out_hw_fmt = NVGPU_DISP_FMT_R8G8B8A8;
      return true;
   case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      *out_hw_fmt = NVGPU_DISP_FMT_A2B10G10R10;
      return true;
   case VK_FORMAT_R16G16B16A16_SFLOAT:
      *out_hw_fmt = NVGPU_DISP_FMT_R16G16B16A16_SFLOAT;
      return true;
   default:
      return false;
   }
}

static void
nvk_wsi_display_ensure_probed(struct nvk_physical_device *pdev,
                              struct nvk_wsi_display_state *st)
{
   if (st->probed)
      return;

   NVGPUDisplayInfo info;
   memset(&info, 0, sizeof(info));
   if (nvgpu_vk_disp_probe_singleton(&info) != 0)
      return;

   st->hw_info = info;
   st->probed = true;

   st->num_connectors = 0;
   for (uint32_t i = 0; i < info.num_outputs && st->num_connectors < NVGPU_DISP_MAX_OUTPUTS; i++) {
      const NVGPUDisplayOutput *out = &info.outputs[i];
      if (!out->connected || !out->edid_valid)
         continue;
      if (out->num_modes == 0 &&
          (!out->pref_width || !out->pref_height || !out->pref_refresh_hz))
         continue;

      struct nvk_wsi_display_connector *c = &st->connectors[st->num_connectors++];
      memset(c, 0, sizeof(*c));
      vk_object_base_init(NULL, &c->base, VK_OBJECT_TYPE_DISPLAY_KHR);
      c->display_id = out->display_id;
      c->display_type = out->display_type;
      c->connector_type = out->connector_type;
      c->vrr_capable = out->vrr_capable;
      c->vrr_min_hz = out->vrr_min_hz;
      c->vrr_max_hz = out->vrr_max_hz;
      if (out->edid[21] && out->edid[22])
         c->dimensions = (VkExtent2D){ out->edid[21] * 10U, out->edid[22] * 10U };
      snprintf(c->name, sizeof(c->name), "RTX5070-%s-%u (id=0x%x)",
               connector_type_str(out->connector_type), i, out->display_id);

      if (out->num_modes > 0) {
         uint32_t count = MIN2(out->num_modes, NVK_MAX_DISP_MODES);
         for (uint32_t j = 0; j < count; j++) {
            struct nvk_wsi_display_mode *m = &c->modes[j];
            vk_object_base_init(NULL, &m->base, VK_OBJECT_TYPE_DISPLAY_MODE_KHR);
            m->display_id = out->display_id;
            m->mode_index = j;
            m->visible_region = (VkExtent2D){ out->modes[j].width, out->modes[j].height };
            m->refresh_rate_mhz = out->modes[j].refresh_mhz;
         }
         c->mode_count = count;
      } else {
         struct nvk_wsi_display_mode *m = &c->modes[0];
         vk_object_base_init(NULL, &m->base, VK_OBJECT_TYPE_DISPLAY_MODE_KHR);
         m->display_id = out->display_id;
         m->mode_index = 0;
         m->visible_region = (VkExtent2D){ out->pref_width, out->pref_height };
         m->refresh_rate_mhz = out->pref_refresh_hz * 1000U;
         c->mode_count = 1;
      }
   }
}

static struct nvk_wsi_display_state *
nvk_get_wsi_display_state(const struct nvk_physical_device *pdev)
{
   return (struct nvk_wsi_display_state *)
      pdev->wsi_device.wsi[VK_ICD_WSI_PLATFORM_DISPLAY];
}

static const struct nvk_wsi_display_connector *
nvk_find_display_connector(const struct nvk_wsi_display_state *st,
                           uint32_t display_id)
{
   if (!st)
      return NULL;
   for (uint32_t i = 0; i < st->num_connectors; i++) {
      if (st->connectors[i].display_id == display_id)
         return &st->connectors[i];
   }
   return NULL;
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
   *pSupported = (surface && surface->platform == VK_ICD_WSI_PLATFORM_DISPLAY)
      ? VK_TRUE : VK_FALSE;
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
      return VK_ERROR_SURFACE_LOST_KHR;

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
   { VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT },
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
   VK_FROM_HANDLE(nvk_device, dev, chain->base.device);
   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);

   /* First pass: return any non-acquired, non-front image whose release fence completed. */
   uint32_t cand_idx = UINT32_MAX;
   uint64_t cand_seq = UINT64_MAX;
   simple_mtx_lock(&chain->present_mtx);
   for (uint32_t i = 0; i < chain->base.image_count; i++) {
      struct nvk_display_image *img = &chain->images[i];
      if (img->acquired_by_app || img->is_scanout_front)
         continue;
      if (img->release_flip_seq == 0ULL || chain->skip_hw ||
          (nvdev && nvgpu_vk_disp_wait_flip(nvdev->nvgpu, chain->display_id,
                                            img->release_flip_seq, 0ULL) == 0)) {
         img->acquired_by_app = true;
         *image_index = i;
         simple_mtx_unlock(&chain->present_mtx);
         return VK_SUCCESS;
      }
      if (img->release_flip_seq < cand_seq) {
         cand_seq = img->release_flip_seq;
         cand_idx = i;
      }
   }
   simple_mtx_unlock(&chain->present_mtx);

   if (cand_idx == UINT32_MAX)
      return VK_NOT_READY;
   if (info->timeout == 0ULL)
      return VK_NOT_READY;
   if (!nvdev)
      return VK_ERROR_SURFACE_LOST_KHR;

   int wrc = nvgpu_vk_disp_wait_flip(nvdev->nvgpu, chain->display_id,
                                     cand_seq, info->timeout);
   if (wrc == 0) {
      simple_mtx_lock(&chain->present_mtx);
      chain->images[cand_idx].acquired_by_app = true;
      simple_mtx_unlock(&chain->present_mtx);
      *image_index = cand_idx;
      return VK_SUCCESS;
   }
   if (wrc == -ETIMEDOUT || wrc == -EBUSY)
      return VK_TIMEOUT;
   return VK_ERROR_SURFACE_LOST_KHR;
}

static VkResult
nvk_display_swapchain_release_images(struct wsi_swapchain *wsi_chain,
                                     uint32_t count, const uint32_t *indices)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   simple_mtx_lock(&chain->present_mtx);
   for (uint32_t i = 0; i < count; i++) {
      if (indices[i] < chain->base.image_count) {
         chain->images[indices[i]].acquired_by_app = false;
      }
   }
   simple_mtx_unlock(&chain->present_mtx);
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

   if (chain->hdr_failed || !dev || !chain->display_id ||
       image_index >= chain->base.image_count)
      return VK_ERROR_SURFACE_LOST_KHR;

   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
   struct nvk_display_image *img = &chain->images[image_index];
   if (!nvdev || !img->vram_pa)
      return VK_ERROR_SURFACE_LOST_KHR;

   /* Extract the GPU render completion semaphore from wsi_common's fence
    * so NvDisplay waits directly in hardware without stalling the CPU. */
   uint32_t wait_sem_id = 0;
   uint64_t wait_sem_val = 0;
   if (chain->base.fences && chain->base.fences[image_index] != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(vk_fence, fence, chain->base.fences[image_index]);
      struct vk_sync *sync = fence ? vk_fence_get_active_sync(fence) : NULL;
      struct vk_sync_binary *bin = sync ? vk_sync_as_binary(sync) : NULL;
      if (bin) {
         struct nvkmd_nvgpu_sync *nvsync =
            nvkmd_nvgpu_sync_from_vk(&bin->timeline);
         if (nvsync) {
            wait_sem_id = nvsync->sem.id;
            wait_sem_val = bin->next_point;
         }
      }
   }

   uint64_t flip_seq = 0;
   if (!chain->skip_hw) {
      NVGPUDisplayFlipParams flip = {
         .display_id = chain->display_id,
         .mode_index = chain->mode_index,
         .vram_pa = img->vram_pa,
         .width = chain->width,
         .height = chain->height,
         .stride_bytes = img->stride_bytes,
         .format = chain->hw_format,
         .is_block_linear = img->is_block_linear,
         .log2_gobs_per_block_y = img->log2_gobs_per_block_y,
         .tearing_immediate = (chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR) ? 1U : 0U,
      };
      if (nvgpu_vk_disp_flip(nvdev->nvgpu, &flip, wait_sem_id, wait_sem_val,
                             &flip_seq) != 0)
         return VK_ERROR_SURFACE_LOST_KHR;
   }

   simple_mtx_lock(&chain->present_mtx);
   img->acquired_by_app = false;
   if (chain->front_image_idx != UINT32_MAX && chain->front_image_idx != image_index) {
      chain->images[chain->front_image_idx].is_scanout_front = false;
      chain->images[chain->front_image_idx].release_flip_seq = flip_seq;
   }
   img->is_scanout_front = true;
   chain->front_image_idx = image_index;
   if (flip_seq > chain->latest_flip_seq)
      chain->latest_flip_seq = flip_seq;
   if (present_id > 0) {
      uint32_t slot = chain->present_ring_wr++ & (NVK_DISP_PRESENT_RING_SIZE - 1U);
      chain->present_ring[slot].present_id = present_id;
      chain->present_ring[slot].flip_seq = flip_seq;
   }
   simple_mtx_unlock(&chain->present_mtx);
   return VK_SUCCESS;
}

static VkResult
nvk_display_swapchain_wait_for_present(struct wsi_swapchain *wsi_chain,
                                       uint64_t waitValue,
                                       uint64_t timeout)
{
   struct nvk_display_swapchain *chain = (struct nvk_display_swapchain *)wsi_chain;
   if (chain->skip_hw)
      return wsi_swapchain_wait_for_present_semaphore(wsi_chain, waitValue, timeout);

   VK_FROM_HANDLE(nvk_device, dev, chain->base.device);
   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);
   if (!nvdev)
      return VK_ERROR_SURFACE_LOST_KHR;

   uint64_t target_seq = 0;
   bool found = false;
   simple_mtx_lock(&chain->present_mtx);
   for (uint32_t i = 0; i < NVK_DISP_PRESENT_RING_SIZE; i++) {
      const struct nvk_display_present_entry *e = &chain->present_ring[i];
      if (e->present_id != 0 && e->present_id <= waitValue &&
          e->flip_seq >= target_seq) {
         target_seq = e->flip_seq;
         found = true;
      }
   }
   if (!found)
      target_seq = chain->latest_flip_seq;
   simple_mtx_unlock(&chain->present_mtx);

   if (!found && target_seq == 0)
      return wsi_swapchain_wait_for_present_semaphore(wsi_chain, waitValue, timeout);

   int wrc = nvgpu_vk_disp_wait_flip(nvdev->nvgpu, chain->display_id,
                                     target_seq, timeout);
   if (wrc == 0)
      return VK_SUCCESS;
   if (wrc == -EBUSY)
      return VK_NOT_READY;
   if (wrc == -ETIMEDOUT)
      return VK_TIMEOUT;
   return VK_ERROR_SURFACE_LOST_KHR;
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
   simple_mtx_destroy(&chain->present_mtx);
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
      .max_cll = (uint16_t)CLAMP(metadata->maxContentLightLevel, 0, UINT16_MAX),
      .max_fall = (uint16_t)CLAMP(metadata->maxFrameAverageLightLevel, 0, UINT16_MAX),
      .bt2020 = true,
   };
   /* vkSetHdrMetadataEXT has no return value. Surface failure is observable
    * at the next queue present, unless the caller supplies a valid update. */
   chain->hdr_failed = nvgpu_vk_disp_set_hdr10_metadata(ndev->nvgpu, &hw) != 0;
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
   VK_FROM_HANDLE(nvk_device, dev, device);
   const struct nvk_physical_device *pdev = nvk_device_physical(dev);
   struct nvkmd_nvgpu_dev *nvdev = nvkmd_nvgpu_dev(dev->nvkmd);

   uint32_t hw_fmt = 0;
   if (!nvk_display_map_format(pCreateInfo->imageFormat, &hw_fmt))
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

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

   /* Ensure nvk_image_can_compress() disables compression on direct scanout images
    * while keeping CAMetalLayer swapchains compressed. */
   chain->base.image_info.wsi.scanout = true;

   simple_mtx_init(&chain->present_mtx, mtx_plain);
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
   chain->hw_format = hw_fmt;
   chain->width = pCreateInfo->imageExtent.width;
   chain->height = pCreateInfo->imageExtent.height;
   chain->front_image_idx = UINT32_MAX;

   const char *skip_env = getenv("NVK_DISP_SKIP_HW");
   chain->skip_hw = (skip_env && atoi(skip_env) != 0);

   if (surf->displayMode != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(nvk_wsi_display_mode, mode, surf->displayMode);
      chain->display_id = mode->display_id;
      chain->mode_index = mode->mode_index;
   }

   for (uint32_t i = 0; i < num_images; i++) {
      res = wsi_create_image(&chain->base, &chain->base.image_info, &chain->images[i].base);
      if (res != VK_SUCCESS) {
         for (uint32_t j = 0; j < i; j++)
            wsi_destroy_image(&chain->base, &chain->images[j].base);
         simple_mtx_destroy(&chain->present_mtx);
         wsi_swapchain_finish(&chain->base);
         vk_free(pAllocator, chain);
         return res;
      }

      VK_FROM_HANDLE(nvk_image, img, chain->images[i].base.image);
      VK_FROM_HANDLE(nvk_device_memory, mem, chain->images[i].base.memory);
      struct nvkmd_nvgpu_mem *nvmem = mem ? nvkmd_nvgpu_mem(mem->mem) : NULL;
      if (!img || !nvmem || nvmem->is_gart || !nvmem->phys_or_iova || img->is_compressed) {
         for (uint32_t j = 0; j <= i; j++)
            wsi_destroy_image(&chain->base, &chain->images[j].base);
         simple_mtx_destroy(&chain->present_mtx);
         wsi_swapchain_finish(&chain->base);
         vk_free(pAllocator, chain);
         return VK_ERROR_INITIALIZATION_FAILED;
      }

      const struct nil_image *nil_img = &img->planes[0].nil;
      chain->images[i].vram_pa = nvmem->phys_or_iova + img->planes[0].plane_offset_B;
      chain->images[i].stride_bytes = nil_img->levels[0].row_stride_B;
      chain->images[i].is_block_linear =
         (nil_img->levels[0].tiling.gob_type != NIL_GOB_TYPE_LINEAR) ? 1U : 0U;
      chain->images[i].log2_gobs_per_block_y = nil_img->levels[0].tiling.y_log2;
   }

   if (!chain->skip_hw) {
      if (!nvdev || !chain->display_id ||
          nvgpu_vk_disp_modeset(nvdev->nvgpu, chain->display_id, chain->mode_index) != 0) {
         for (uint32_t j = 0; j < num_images; j++)
            wsi_destroy_image(&chain->base, &chain->images[j].base);
         simple_mtx_destroy(&chain->present_mtx);
         wsi_swapchain_finish(&chain->base);
         vk_free(pAllocator, chain);
         return VK_ERROR_SURFACE_LOST_KHR;
      }

      const struct nvk_wsi_display_state *dst = nvk_get_wsi_display_state(pdev);
      const struct nvk_wsi_display_connector *conn =
         nvk_find_display_connector(dst, chain->display_id);
      if (conn && conn->vrr_capable) {
         const char *vrr_env = getenv("NVK_DISPLAY_VRR");
         bool want_vrr = (chain->base.present_mode == VK_PRESENT_MODE_IMMEDIATE_KHR ||
                          chain->base.present_mode == VK_PRESENT_MODE_MAILBOX_KHR ||
                          (vrr_env && atoi(vrr_env) != 0));
         if (vrr_env && atoi(vrr_env) == 0)
            want_vrr = false;
         NVGPUDisplayVrrConfig vrr_cfg = {
            .display_id = chain->display_id,
            .enable = want_vrr,
            .min_refresh_hz = conn->vrr_min_hz,
            .max_refresh_hz = conn->vrr_max_hz,
         };
         if (nvgpu_vk_disp_set_vrr(nvdev->nvgpu, &vrr_cfg) == 0)
            chain->vrr_enabled = want_vrr;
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
            .physicalDimensions = c->dimensions,
            .physicalResolution = c->modes[0].visible_region,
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
            .physicalDimensions = c->dimensions,
            .physicalResolution = c->modes[0].visible_region,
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

   uint32_t planes = st->hw_info.num_heads;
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

   uint32_t planes = st->hw_info.num_heads;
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
          c->modes[i].visible_region.height == pCreateInfo->parameters.visibleRegion.height &&
          c->modes[i].refresh_rate_mhz == pCreateInfo->parameters.refreshRate) {
         *pMode = nvk_wsi_display_mode_to_handle(&c->modes[i]);
         return VK_SUCCESS;
      }
   }
   *pMode = VK_NULL_HANDLE;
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
   VK_FROM_HANDLE(nvk_instance, instance, _instance);
   if (!instance || !pCreateInfo || !pSurface)
      return VK_ERROR_INITIALIZATION_FAILED;

   VkIcdSurfaceDisplay *surface =
      vk_zalloc2(&instance->vk.alloc, pAllocator, sizeof(*surface), 8,
                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!surface)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkExtent2D extent = pCreateInfo->imageExtent;
   if ((extent.width == 0 || extent.height == 0) &&
       pCreateInfo->displayMode != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(nvk_wsi_display_mode, mode, pCreateInfo->displayMode);
      extent = mode->visible_region;
   }

   surface->base.platform = VK_ICD_WSI_PLATFORM_DISPLAY;
   surface->displayMode = pCreateInfo->displayMode;
   surface->planeIndex = pCreateInfo->planeIndex;
   surface->planeStackIndex = pCreateInfo->planeStackIndex;
   surface->transform = pCreateInfo->transform;
   surface->globalAlpha = pCreateInfo->globalAlpha;
   surface->alphaMode = pCreateInfo->alphaMode;
   surface->imageExtent = extent;

   *pSurface = VkIcdSurfaceBase_to_handle(&surface->base);
   return VK_SUCCESS;
}

#endif /* __APPLE__ */
