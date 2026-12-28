/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef NVK_DEVICE_H
#define NVK_DEVICE_H 1

#include "nvk_private.h"

#include "nvk_edb_bview_cache.h"
#include "nvk_descriptor_table.h"
#include "nvk_heap.h"
#include "nvk_queue.h"
#include "nvk_upload_queue.h"
#include "vk_device.h"
#include "vk_meta.h"
#include "vk_queue.h"
#ifdef __APPLE__
#include <pthread.h>
#endif

struct nvk_physical_device;
struct nvkmd_dev;
struct nvkmd_mem;
struct vk_pipeline_cache;

enum nvk_dispatch_table {
   NVK_DEVICE_DISPATCH_TABLE,
   NVK_DISPATCH_TABLE_COUNT,
};

struct nvk_slm_area {
   simple_mtx_t mutex;
   struct nvkmd_mem *mem;
   uint32_t bytes_per_warp;
   uint32_t bytes_per_tpc;
};

struct nvkmd_mem *
nvk_slm_area_get_mem_ref(struct nvk_slm_area *area,
                         uint32_t *bytes_per_warp_out,
                         uint32_t *bytes_per_mp_out);

struct nvk_cmd_host_slab;

struct nvk_device {
   struct vk_device vk;

   struct nvkmd_dev *nvkmd;

   struct nvk_upload_queue upload;

   struct nvkmd_mem *zero_page;
   struct nvk_descriptor_table images;
   struct nvk_descriptor_table samplers;
   struct nvk_edb_bview_cache edb_bview_cache;
   struct nvk_heap shader_heap;
   struct nvk_heap event_heap;
   struct nvk_heap qmd_heap;
   struct nvk_slm_area slm;
   struct nvkmd_mem *vab_memory;

   struct u_printf_ctx printf;

   struct vk_meta_device meta;

   struct nvk_shader *copy_queries;
   struct nvk_shader *copy_indirect;
   struct nvk_shader *clear_r32g32b32;
   struct nvk_shader *rt_indirect_prep;
   uint32_t rt_stage_id_alloc;

   simple_mtx_t wsi_blit_queue_mtx;
   struct nvk_queue *wsi_blit_queue;

#ifdef __APPLE__
   pthread_rwlock_t promo_rwlock;

   simple_mtx_t vram_desc_pools_mtx;
   struct list_head vram_desc_pools;
   uint32_t vram_desc_dirty_total;
   uint32_t vram_desc_flush_in_flight;

   simple_mtx_t cmd_slab_mtx;
   struct nvkmd_mem *cmd_vram_slab;
   struct nvkmd_mem *cmd_gart_slab;
   uint32_t cmd_slab_used_B;
   struct nvkmd_mem *cmd_push_gart_slab;
   uint32_t cmd_push_slab_used_B;
   struct nvkmd_mem *cmd_upload_ro_slab;
   uint32_t cmd_upload_ro_used_B;
   struct nvkmd_mem *cmd_push_bar1_slab;
   struct nvk_cmd_host_slab *cmd_push_host_slab;
   uint32_t cmd_push_bar1_used_B;
   struct nvkmd_mem *cmd_upload_bar1_slab;
   struct nvk_cmd_host_slab *cmd_upload_host_slab;
   uint32_t cmd_upload_bar1_used_B;

   struct nvkmd_mem *diag_as_mem;
   uint32_t diag_as_slots;
   uint32_t diag_as_printed;
   uint64_t diag_as_seen;
   uint32_t diag_as_tlas_logged;
   uint32_t diag_as_refit_logged;
   struct {
      uint64_t va;
      uint32_t leaves;
      uint32_t active_int;
      uint8_t is_tlas;
      uint8_t is_refit;
   } diag_as_meta[64];

   struct nvkmd_mem *diag_ttu_mem;
   uint32_t diag_ttu_prints;
#endif
};

VK_DEFINE_HANDLE_CASTS(nvk_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)

VkResult nvk_device_ensure_slm(struct nvk_device *dev,
                               uint32_t slm_bytes_per_lane,
                               uint32_t crs_bytes_per_warp);

static inline const struct nvk_physical_device *
nvk_device_physical(const struct nvk_device *dev)
{
   return (struct nvk_physical_device *)dev->vk.physical;
}

static inline struct nvk_physical_device *
nvk_device_physical_mut(struct nvk_device *dev)
{
   return (struct nvk_physical_device *)dev->vk.physical;
}

VkResult nvk_device_init_meta(struct nvk_device *dev);
void nvk_device_finish_meta(struct nvk_device *dev);

VkResult nvk_device_init_low_latency(struct nvk_device *dev);
void nvk_device_finish_low_latency(struct nvk_device *dev);

#ifdef __APPLE__
VkResult nvk_device_flush_vram_desc_pools(struct nvk_device *dev);
void nvk_as_diag_flush(struct nvk_device *dev, bool force);
void nvk_ttu_diag_flush(struct nvk_device *dev, bool force);
#endif

#endif
