/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef NVK_CMD_POOL_H
#define NVK_CMD_POOL_H

#include "nvk_private.h"

#include "vk_command_pool.h"

#define NVK_CMD_MEM_SIZE 64*1024

struct nvkmd_mem;

/* Recyclable command buffer BO, used for both push buffers and upload */
struct nvk_cmd_mem {
   struct nvkmd_mem *mem;
#ifdef __APPLE__
   /* When non-NULL, mem is pure unmapped GDDR7 VRAM and staging_mem is the
    * CPU-writable coherent DART GART backing DMA'd to mem on queue submit.
    * mem_offset_B is the sub-allocation offset inside a 2 MiB huge-page slab. */
   struct nvkmd_mem *staging_mem;
   uint32_t mem_offset_B;
   uint32_t used_B;
   uint32_t synced_B;
#endif

   /** Link in nvk_cmd_pool::free_bos or nvk_cmd_buffer::bos */
   struct list_head link;
};

#define NVK_CMD_QMD_SIZE 256

struct nvk_cmd_qmd {
   uint64_t addr;
   void *map;

   /** Link in nvk_cmd_pool::free_qmd or nvk_cmd_buffer::owned_qmd */
   struct list_head link;
};

struct nvk_cmd_pool {
   struct vk_command_pool vk;

   /** List of nvk_cmd_mem */
   struct list_head free_mem;
   struct list_head free_gart_mem;
   struct list_head free_qmd;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(nvk_cmd_pool, vk.base, VkCommandPool,
                               VK_OBJECT_TYPE_COMMAND_POOL)

static inline struct nvk_device *
nvk_cmd_pool_device(struct nvk_cmd_pool *pool)
{
   return (struct nvk_device *)pool->vk.base.device;
}

VkResult nvk_cmd_pool_alloc_mem(struct nvk_cmd_pool *pool,
                                bool force_gart,
                                struct nvk_cmd_mem **mem_out);
VkResult nvk_cmd_pool_alloc_qmd(struct nvk_cmd_pool *pool,
                                struct nvk_cmd_qmd **qmd_out);

void nvk_cmd_pool_free_mem_list(struct nvk_cmd_pool *pool,
                                struct list_head *mem_list);
void nvk_cmd_pool_free_gart_mem_list(struct nvk_cmd_pool *pool,
                                     struct list_head *mem_list);
void nvk_cmd_pool_free_qmd_list(struct nvk_cmd_pool *pool,
                                struct list_head *mem_list);

#ifdef __APPLE__
bool nvk_cmd_upload_vram_enabled(void);
#endif
#endif /* NVK_CMD_POOL_H */
