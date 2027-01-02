/*
 * Copyright © 2026 Antigravity / NVGPU-macOS Contributors
 * SPDX-License-Identifier: MIT
 */

#include "nvkmd_nvgpu.h"

#include "util/cache_ops.h"
#include "util/os_misc.h"
#include "vk_log.h"

#include <stdio.h>
#include <string.h>

VkResult
nvkmd_nvgpu_try_create_pdev(struct vk_object_base *log_obj,
                            enum nvk_debug debug_flags,
                            struct nvkmd_pdev **pdev_out)
{
   NVGPUVkDeviceInfo hw;
   if (nvgpu_vk_probe(&hw) != 0)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   if (hw.pci_vendor_id != NVIDIA_VENDOR_ID || (hw.chipset & 0xfff0U) != 0x01b0U)
      return VK_ERROR_INCOMPATIBLE_DRIVER;

   struct nvkmd_nvgpu_pdev *pdev = CALLOC_STRUCT(nvkmd_nvgpu_pdev);
   if (pdev == NULL)
      return vk_error(log_obj, VK_ERROR_OUT_OF_HOST_MEMORY);

   pdev->base.ops = &nvkmd_nvgpu_pdev_ops;
   pdev->base.debug_flags = debug_flags;

   struct nv_device_info *info = &pdev->base.dev_info;
   memset(info, 0, sizeof(*info));

   info->type = NV_DEVICE_TYPE_DIS;
   info->device_id = hw.pci_device_id;
   info->chipset = hw.chipset;
   snprintf(info->device_name, sizeof(info->device_name), "%s", hw.device_name);
   snprintf(info->chipset_name, sizeof(info->chipset_name), "GB20%u", hw.chipset & 0xfU);

   info->pci.domain = 0;
   info->pci.bus = hw.pci_bus;
   info->pci.dev = hw.pci_dev;
   info->pci.func = hw.pci_func;
   info->pci.revision_id = hw.pci_revision_id;

   info->sm = hw.sm; /* 120 (Blackwell sm_120) */
   info->gpc_count = hw.gpc_count;
   info->tpc_count = hw.tpc_count;
   info->mp_per_tpc = 2;
   info->max_warps_per_mp = (uint8_t)hw.max_warps_per_mp;
   info->max_blocks_per_mp = 24;

   info->has_transfer_queue = true;
   info->has_video = true;
   /* Apple Silicon cache line size is 128 B (avoid Linux ARM64 mrs ctr_el0 SIGILL in EL0) */
   info->nc_atom_size_B = 128;

   info->cls_copy = hw.cls_copy;       /* 0xCAB5 BLACKWELL_DMA_COPY_B */
   info->cls_eng2d = hw.cls_eng2d;     /* 0x902D FERMI_TWOD_A */
   info->cls_eng3d = hw.cls_eng3d;     /* 0xCE97 BLACKWELL_B */
   info->cls_m2mf = hw.cls_m2mf;       /* 0xCD40 BLACKWELL_INLINE_TO_MEMORY_A */
   info->cls_compute = hw.cls_compute; /* 0xCEC0 BLACKWELL_COMPUTE_B */
   info->cls_gpfifo = BLACKWELL_CHANNEL_GPFIFO_B; /* 0xCA6F */

   info->vram_size_B = hw.vram_size_bytes;
   /* Expose usable Write-Combining BAR1 direct-VRAM pool (matches nvgpu_vk.c's
    * 4-slot low + 4-slot high = 16 MiB guard: 256 MB -> 240 MB, 512 MB -> 496 MB,
    * 4,096 MB -> 4,080 MB). */
   const char *no_bar1_env = getenv("NVGPU_NO_BAR1");
   bool no_bar1 = (no_bar1_env && no_bar1_env[0] != '\0' && no_bar1_env[0] != '0');
   const uint64_t bar1_guard_B = 16ULL << 20;
   const uint64_t bar1_aligned_B = hw.bar1_size_bytes & ~((2ULL << 20) - 1ULL);
   uint64_t usable_bar1_B = (!no_bar1 && bar1_aligned_B >= (256ULL << 20))
                            ? (bar1_aligned_B - bar1_guard_B) : 0ULL;
   if (info->vram_size_B > 0 && usable_bar1_B > info->vram_size_B)
      usable_bar1_B = info->vram_size_B;
   info->bar_size_B = usable_bar1_B;

   /* Blackwell sm_120 shared memory configuration (matches nouveau_device.c) */
   static const uint16_t sm120_smem_kB[6] = { 0, 8, 16, 32, 64, 100 };
   info->sm_smem_size_count = 6;
   typed_memcpy(info->sm_smem_sizes_kB, sm120_smem_kB, 6);
   info->max_smem_per_wg_kB = 99;
   if (hw.has_zcull_info && !getenv("NVGPU_NO_ZCULL") &&
       hw.zcull_info.aliquot_total > 0 &&
       hw.zcull_info.pixel_squares_by_aliquots > 0 &&
       hw.zcull_info.subregion_count > 0 &&
       hw.zcull_info.subregion_count <= 16 &&
       hw.zcull_info.subregion_width_align_pixels > 0 &&
       hw.zcull_info.subregion_height_align_pixels > 0) {
      STATIC_ASSERT(sizeof(info->zcull_info) == sizeof(hw.zcull_info));
      memcpy(&info->zcull_info, &hw.zcull_info, sizeof(info->zcull_info));
      info->has_zcull_info = true;
   } else {
      info->has_zcull_info = false;
   }

   pdev->base.kmd_info = (struct nvkmd_info) {
      .has_dma_buf = true,
      .has_get_vram_used = true,
      .has_get_gart_used = true,
      .has_alloc_tiled = true,
      .has_map_fixed = true,
      .has_overmap = true,
      .has_compression = true,
   };

   /* Align VA binds & placed maps to Apple Silicon 16 KB OS VM page size
    * (required for zero-copy Metal WSI newBufferWithBytesNoCopy and mach_vm_remap). */
   pdev->base.bind_align_B = 16384;

   pdev->timeline_sync_type = nvkmd_nvgpu_sync_get_type();
   pdev->binary_sync_type = vk_sync_binary_get_type(&pdev->timeline_sync_type);
   pdev->sync_types[0] = &pdev->timeline_sync_type;
   pdev->sync_types[1] = &pdev->binary_sync_type.sync;
   pdev->sync_types[2] = NULL;
   pdev->base.sync_types = pdev->sync_types;

   *pdev_out = &pdev->base;
   return VK_SUCCESS;
}

static void
nvkmd_nvgpu_pdev_destroy(struct nvkmd_pdev *_pdev)
{
   struct nvkmd_nvgpu_pdev *pdev = nvkmd_nvgpu_pdev(_pdev);
   FREE(pdev);
}

static uint64_t
nvkmd_nvgpu_pdev_get_vram_used(struct nvkmd_pdev *_pdev)
{
   (void)_pdev;
   return nvgpu_vk_get_vram_used_active();
}

static uint64_t
nvkmd_nvgpu_pdev_get_bar1_used(struct nvkmd_pdev *_pdev)
{
   (void)_pdev;
   return nvgpu_vk_get_bar1_used_active();
}

static uint64_t
nvkmd_nvgpu_pdev_get_gart_used(struct nvkmd_pdev *_pdev)
{
   (void)_pdev;
   return nvgpu_vk_get_gart_used_active();
}

static uint64_t
nvkmd_nvgpu_pdev_get_gart_budget(struct nvkmd_pdev *_pdev)
{
   (void)_pdev;
   return nvgpu_vk_get_gart_budget_active();
}

static uint64_t
nvkmd_nvgpu_pdev_get_gart_available(struct nvkmd_pdev *pdev)
{
   return nvgpu_vk_get_gart_available_active();
}

static int
nvkmd_nvgpu_pdev_get_drm_primary_fd(struct nvkmd_pdev *_pdev)
{
   (void)_pdev;
   return -1;
}

const struct nvkmd_pdev_ops nvkmd_nvgpu_pdev_ops = {
   .destroy = nvkmd_nvgpu_pdev_destroy,
   .get_vram_used = nvkmd_nvgpu_pdev_get_vram_used,
   .get_bar1_used = nvkmd_nvgpu_pdev_get_bar1_used,
   .get_gart_used = nvkmd_nvgpu_pdev_get_gart_used,
   .get_gart_budget = nvkmd_nvgpu_pdev_get_gart_budget,
   .get_gart_available = nvkmd_nvgpu_pdev_get_gart_available,
   .get_drm_primary_fd = nvkmd_nvgpu_pdev_get_drm_primary_fd,
   .create_dev = nvkmd_nvgpu_create_dev,
};
