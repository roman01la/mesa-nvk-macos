/*
 * Copyright © 2024 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */
#ifndef NVK_UPLOAD_QUEUE_H
#define NVK_UPLOAD_QUEUE_H 1

#include "nvk_mem_stream.h"

#include "nv_push.h"
#include "util/simple_mtx.h"

struct nvk_device;
struct nvkmd_ctx;

struct nvk_upload_queue {
   simple_mtx_t mutex;

   struct nvkmd_ctx *ctx;
   struct nvk_mem_stream stream;
   uint64_t last_time_point;

   uint32_t push_data[16384];
   struct nv_push push;

   uint32_t *last_launch_dma_dw;
   uint32_t last_launch_dma_val;
   uint32_t disjoint_unflushed_B;
   uint64_t dirty_bloom[256];
   bool dirty_all;
   bool shadow_disjoint_batch;
   bool disable_pipeline;
};

VkResult nvk_upload_queue_init(struct nvk_device *dev,
                               struct nvk_upload_queue *queue);

void nvk_upload_queue_finish(struct nvk_device *dev,
                             struct nvk_upload_queue *queue);

VkResult nvk_upload_queue_flush(struct nvk_device *dev,
                                struct nvk_upload_queue *queue,
                                uint64_t *time_point_out);

VkResult nvk_upload_queue_sync(struct nvk_device *dev,
                               struct nvk_upload_queue *queue);

VkResult nvk_upload_queue_upload(struct nvk_device *dev,
                                 struct nvk_upload_queue *queue,
                                 uint64_t dst_addr,
                                 const void *src, size_t size);

VkResult nvk_upload_queue_upload_disjoint(struct nvk_device *dev,
                                          struct nvk_upload_queue *queue,
                                          uint64_t dst_addr,
                                          const void *src, size_t size);

VkResult nvk_upload_queue_fill(struct nvk_device *dev,
                               struct nvk_upload_queue *queue,
                               uint64_t dst_addr, uint32_t data, size_t size);

VkResult nvk_upload_queue_copy_va(struct nvk_device *dev,
                                  struct nvk_upload_queue *queue,
                                  uint64_t dst_addr, uint64_t src_addr,
                                  size_t size, bool disjoint);

#endif /* NVK_UPLOAD_QUEUE_H */
